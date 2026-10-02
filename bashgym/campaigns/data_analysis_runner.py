"""Pinned SmolDataEnvs data-analysis evaluation through the campaign evaluator ABI.

The model receives the upstream chat prompt and writes one Python program. The
program runs in Docker against the task's staged data, mounted read-only at
/home/user/input; the last printed line is graded on the host with the vendored
SmolDataEnvs grader, so the gold answer never enters the sandbox. Code
extraction, the command-shaped-answer rule and last-line selection follow
FineEnvs ``04-smoldataenvs/scripts/rollout.py`` (Apache-2.0).

As in the coding runner, an infrastructure failure stops the evaluation and
marks it incomplete instead of shrinking the denominator. Smoke scope exits 3
and cannot produce a completed seal. Profiles must collect both
autoresearch_evaluation.json and data_analysis_task_results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import signal
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from bashgym.campaigns.autoresearch_evidence import (
    MAX_AUTORESEARCH_EVALUATION_BYTES,
    AutoResearchEvaluationContext,
    AutoResearchEvaluationEvidence,
)
from bashgym.campaigns.contracts import FrozenContractModel, Identifier, utc_now
from bashgym.campaigns.first_party_coding_runner import (
    CodingTaskProvenance,
    LocalCompletion,
    _error_category,
    _read_file,
    run_evaluation_process,
    validate_model_directory,
)
from bashgym.environments.contracts import BuildSpec, EnvironmentSpec, RolloutSpec, VerifierSpec
from bashgym.environments.docker_coding import DockerCodingEpisode, validate_pinned_image
from bashgym.environments.short_answer_grader import grade

INPUT_MOUNT = "/home/user/input"
PROGRAM_REPORT_SCHEMA = "bashgym.data_analysis_program.v1"
TASK_RESULTS_NAME = "data_analysis_task_results.json"
MAX_PREDICTION_CHARS = 4096


class DataAnalysisRunnerConfig(FrozenContractModel):
    schema_version: Literal["data_analysis_config.v1"]
    scope: Literal["smoke", "development"]
    split: str = Field(min_length=1, max_length=160)
    source: str = Field(min_length=1, max_length=160)
    revision: str = Field(min_length=1, max_length=160)
    expected_task_count: int = Field(strict=True, ge=1, le=10000)
    primary_metric: Identifier
    sandbox_image: str
    data_root: str = Field(min_length=1, max_length=4096)
    max_input_tokens: int = Field(strict=True, ge=1, le=131072)
    max_new_tokens: int = Field(strict=True, ge=1, le=32768)
    generation_timeout_seconds: float = Field(gt=0, le=3600, allow_inf_nan=False)
    program_timeout_seconds: int = Field(strict=True, ge=1, le=600)
    sandbox_memory_limit: str = Field(pattern=r"^[1-9][0-9]*[mg]$")
    sandbox_cpu_limit: float = Field(gt=0, le=64, allow_inf_nan=False)
    dtype: Literal["float32", "float16", "bfloat16"]
    device: str
    seed: int = Field(strict=True, ge=0, le=2**32 - 1)
    chat_template_kwargs: dict[Identifier, bool] = Field(default_factory=dict, max_length=8)
    math_verify: bool
    max_seconds: int = Field(strict=True, ge=1, le=86400)

    @field_validator("sandbox_image")
    @classmethod
    def pinned_image(cls, value):
        return validate_pinned_image(value)

    @field_validator("device")
    @classmethod
    def exact_device(cls, value):
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", value):
            raise ValueError("data_analysis_device_invalid")
        return value

    @field_validator("data_root")
    @classmethod
    def absolute_data_root(cls, value):
        if not Path(value).is_absolute():
            raise ValueError("data_analysis_data_root_must_be_absolute")
        return value


class ChatMessage(FrozenContractModel):
    role: Literal["system", "user"]
    content: str = Field(min_length=1, max_length=131072)


class TaskFile(FrozenContractModel):
    path: str = Field(min_length=1, max_length=1024)
    size: int = Field(strict=True, ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TaskData(FrozenContractModel):
    prefix: str = Field(pattern=r"^[A-Za-z0-9._-]+$", max_length=512)
    files: list[TaskFile] = Field(min_length=1, max_length=10000)


class DataAnalysisTask(FrozenContractModel):
    task_id: str = Field(min_length=1, max_length=240)
    messages: list[ChatMessage] = Field(min_length=1, max_length=8)
    answer: str = Field(min_length=1, max_length=4096)
    reward_mode: str = Field(max_length=64)
    atol: float = Field(ge=0, allow_inf_nan=False)
    rtol: float = Field(ge=0, allow_inf_nan=False)
    difficulty_tier: str = Field(min_length=1, max_length=64)
    data: TaskData
    provenance: CodingTaskProvenance


def load_tasks(
    path: Path, context: AutoResearchEvaluationContext, config: DataAnalysisRunnerConfig
) -> list[DataAnalysisTask]:
    data = _read_file(path, 64 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != context.dataset_content_digest:
        raise ValueError("data_analysis_dataset_digest_mismatch")
    tasks = [DataAnalysisTask.model_validate_json(row) for row in data.splitlines() if row.strip()]
    if len(tasks) != config.expected_task_count or len({t.task_id for t in tasks}) != len(tasks):
        raise ValueError("data_analysis_dataset_task_count_invalid")
    expected = {key: getattr(config, key) for key in ("split", "source", "revision")}
    if any(task.provenance.model_dump() != expected for task in tasks):
        raise ValueError("data_analysis_dataset_provenance_mismatch")
    return tasks


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_task_data(tasks: list[DataAnalysisTask], data_root: Path) -> None:
    """Require each prefix directory to hold exactly the pinned files and bytes."""
    verified: dict[str, TaskData] = {}
    for task in tasks:
        prior = verified.get(task.data.prefix)
        if prior is not None:
            if prior != task.data:
                raise ValueError("data_analysis_prefix_manifest_conflict")
            continue
        directory = data_root / task.data.prefix
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("data_analysis_data_missing")
        present = {
            item.relative_to(directory).as_posix(): item
            for item in directory.rglob("*")
            if not item.is_dir() or item.is_symlink()
        }
        if set(present) != {item.path for item in task.data.files}:
            raise ValueError("data_analysis_data_files_mismatch")
        for item in task.data.files:
            path = present[item.path]
            if path.is_symlink() or path.stat().st_size != item.size:
                raise ValueError("data_analysis_data_digest_mismatch")
            if _file_sha256(path) != item.sha256:
                raise ValueError("data_analysis_data_digest_mismatch")
        verified[task.data.prefix] = task.data


class ChatCompletion(LocalCompletion):
    """Greedy local generation from chat messages through the model's own template."""

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self._load()
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **self.config.chat_template_kwargs,
        )
        return self._generate(inputs)


CODE_RE = re.compile(r"```(?:python3?|py)?\s*\n(.*?)```", re.S | re.I)
_COMMAND_SHAPED = re.compile(
    r"(^|\s)(echo|printf|cat|python3?|bash|sh|tee|awk|sed)\b|\|{1,2}\s*\S+|\S\s*>{1,2}\s*\S+|\$\(|`",
)


def extract_code(completion: str) -> str:
    """Last fenced block wins; unfenced text is treated as the program."""
    blocks = CODE_RE.findall(completion or "")
    return blocks[-1].strip() if blocks else (completion or "").strip()


def looks_like_a_command(answer: str) -> bool:
    """True when the printed 'answer' is the shell line that would produce it."""
    return bool(answer) and bool(_COMMAND_SHAPED.search(answer.strip()))


# Runs the model program with the upstream timeout and working directory and
# reports only its last non-empty stdout line; partial output still counts.
PROGRAM_HARNESS = """import json, os, subprocess, sys
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", MPLBACKEND="Agg")
try:
    result = subprocess.run([sys.executable, "/workspace/solve.py"], cwd="{input_mount}",
                            env=env, capture_output=True, timeout={timeout})
    stdout, code, timed_out = result.stdout, result.returncode, False
except subprocess.TimeoutExpired as exc:
    stdout, code, timed_out = exc.stdout or b"", None, True
lines = [line.strip() for line in stdout.decode("utf-8", "replace").splitlines() if line.strip()]
print(json.dumps({{"schema_version": "{schema}", "last_line": lines[-1][:{limit}] if lines else "",
                  "exit_code": code, "timed_out": timed_out}}))
"""


def evaluate_task(
    task: DataAnalysisTask, completion: str, config: DataAnalysisRunnerConfig
) -> tuple[str, str, str]:
    """Return (status, prediction, grade method) for one completion."""
    code = extract_code(completion)
    try:
        compile(code, "<solve>", "exec")
    except (SyntaxError, ValueError):
        return "failed", "", "syntax_error"
    harness = PROGRAM_HARNESS.format(
        input_mount=INPUT_MOUNT,
        timeout=config.program_timeout_seconds,
        schema=PROGRAM_REPORT_SCHEMA,
        limit=MAX_PREDICTION_CHARS,
    )
    timeout = config.program_timeout_seconds + 30
    spec = EnvironmentSpec(
        id="data-analysis-" + hashlib.sha256(task.task_id.encode()).hexdigest()[:24],
        instruction="Run the pinned data-analysis program.",
        source="registered_data_analysis_benchmark",
        domain="data_analysis",
        build=BuildSpec(dockerfile="", network_disabled=True),
        rollout=RolloutSpec(timeout_sec=timeout + 10),
        verifier=VerifierSpec(
            kind="coding_unittest",
            path="verify.py",
            timeout_sec=timeout,
            metadata={"test_count": 1},
        ),
        files={"verify.py": harness, "solve.py": code},
        metadata={"protected_paths": ["solve.py"]},
    )
    data_directory = Path(config.data_root) / task.data.prefix
    with DockerCodingEpisode(
        spec,
        image=config.sandbox_image,
        memory_limit=config.sandbox_memory_limit,
        cpu_limit=config.sandbox_cpu_limit,
        read_only_mounts={INPUT_MOUNT: data_directory},
    ) as episode:
        observation = episode.run("python -I /workspace/verify.py", verifier=True)
        if (
            observation.timeout
            or observation.blocked
            or observation.exit_code != 0
            or episode.tampered()
        ):
            return "infrastructure_error", "", "sandbox_failure"
        try:
            report = json.loads(observation.stdout.splitlines()[-1])
            prediction = report["last_line"]
            if (
                report["schema_version"] != PROGRAM_REPORT_SCHEMA
                or not isinstance(prediction, str)
                or type(report["timed_out"]) is not bool
            ):
                raise ValueError("data_analysis_report_invalid")
        except (KeyError, TypeError, ValueError, IndexError):
            return "infrastructure_error", "", "report_invalid"
    if not prediction:
        return "failed", "", "no_output"
    if looks_like_a_command(prediction):
        return "failed", prediction, "command_answer"
    result = grade(
        task.answer,
        prediction,
        reward_mode=task.reward_mode,
        abs_tol=task.atol,
        rel_tol=task.rtol,
        math_verify=config.math_verify,
    )
    return ("passed" if result.reward == 1.0 else "failed"), prediction, result.method


def run(
    context_path: Path,
    model_directory: Path,
    dataset_path: Path,
    output_path: Path,
    config_path: Path,
    *,
    complete=None,
    evaluate=None,
) -> AutoResearchEvaluationEvidence:
    context = AutoResearchEvaluationContext.model_validate_json(_read_file(context_path, 65536))
    config = DataAnalysisRunnerConfig.model_validate_json(_read_file(config_path, 65536))
    tasks = load_tasks(dataset_path, context, config)
    verify_task_data(tasks, Path(config.data_root))
    model_directory = validate_model_directory(model_directory)
    task_results_path = output_path.with_name(TASK_RESULTS_NAME)
    if output_path == task_results_path or any(
        path.is_symlink() or path.exists() for path in (output_path, task_results_path)
    ):
        raise ValueError("data_analysis_output_already_exists")
    complete = complete or ChatCompletion(model_directory, config)
    evaluate = evaluate or evaluate_task
    started = utc_now()
    counts = dict.fromkeys(
        ("passed", "failed", "generation_timeout", "infrastructure_error", "not_run"), 0
    )
    tiers: dict[str, dict[str, int]] = {}
    outcomes = []
    for index, task in enumerate(tasks):
        tier = tiers.setdefault(task.difficulty_tier, {"tasks": 0, "passed": 0})
        tier["tasks"] += 1
        try:
            completion = complete([message.model_dump() for message in task.messages])
            if not isinstance(completion, str) or len(completion.encode()) > 1024 * 1024:
                raise ValueError("data_analysis_completion_invalid")
        except Exception as exc:
            status = (
                "generation_timeout" if isinstance(exc, TimeoutError) else ("infrastructure_error")
            )
            category = (
                "data_analysis_generation_timeout"
                if status == "generation_timeout"
                else _error_category(exc, "generation")
            )
            counts[status] += 1
            outcomes.append({"task_id": task.task_id, "status": status, "error_category": category})
            break
        try:
            status, prediction, method = evaluate(task, completion, config)
        except Exception as exc:
            status, prediction, method = "infrastructure_error", "", None
            outcomes.append(
                {
                    "task_id": task.task_id,
                    "status": status,
                    "error_category": _error_category(exc, "evaluation"),
                }
            )
            counts[status] += 1
            break
        if status not in {"passed", "failed", "infrastructure_error"}:
            status, method = "infrastructure_error", "evaluation_invalid_status"
        counts[status] += 1
        tier["passed"] += status == "passed"
        outcome = {"task_id": task.task_id, "status": status}
        if status == "infrastructure_error":
            outcome["error_category"] = method or "evaluation_infrastructure_error"
            outcomes.append(outcome)
            break
        outcome.update(prediction=prediction[:MAX_PREDICTION_CHARS], grade_method=method)
        outcomes.append(outcome)
    counts["not_run"] = len(tasks) - len(outcomes)
    for task in tasks[len(outcomes) :]:
        tiers.setdefault(task.difficulty_tier, {"tasks": 0, "passed": 0})["tasks"] += 1
        outcomes.append({"task_id": task.task_id, "status": "not_run"})
    task_results = json.dumps(
        {
            "schema_version": "data_analysis_task_results.v1",
            "scope": config.scope,
            "max_seconds": config.max_seconds,
            "attempt_id": context.attempt_id,
            "dataset_content_digest": context.dataset_content_digest,
            "evaluated_model_manifest_digest": context.evaluated_model_manifest_digest,
            "tasks": outcomes,
        },
        sort_keys=True,
    ).encode()
    if len(task_results) > 8 * 1024 * 1024:
        raise ValueError("data_analysis_task_results_too_large")
    evidence = AutoResearchEvaluationEvidence(
        **context.model_dump(exclude={"schema_version", "workspace_id", "dataset_content_digest"}),
        metrics={config.primary_metric: counts["passed"] / len(tasks)},
        slice_metrics={
            "data_analysis_benchmark": {
                "scope": config.scope,
                "max_seconds": config.max_seconds,
                "split": config.split,
                "task_count": len(tasks),
                "task_results_file": task_results_path.name,
                "task_results_sha256": hashlib.sha256(task_results).hexdigest(),
                **counts,
                "tiers": dict(sorted(tiers.items())),
                "complete": not (counts["infrastructure_error"] or counts["generation_timeout"]),
                "adversarial_reward_integrity_verified": False,
            }
        },
        started_at=started,
        completed_at=utc_now(),
    )
    encoded = evidence.model_dump_json(indent=2).encode()
    if len(encoded) > MAX_AUTORESEARCH_EVALUATION_BYTES:
        raise ValueError("data_analysis_evidence_too_large")
    with task_results_path.open("xb") as handle:
        handle.write(task_results)
    with output_path.open("xb") as handle:
        handle.write(encoded)
    return evidence


def _run_child(context, model_directory, dataset, output, config) -> None:
    """Allow normal context cleanup before the supervisor's forced-stop fallback."""

    def interrupted(signum, frame):
        raise KeyboardInterrupt("data_analysis_evaluation_interrupted")

    previous = {}
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, interrupted)
        run(*(Path(value) for value in (context, model_directory, dataset, output, config)))
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("context", "model-dir", "dataset", "output", "config"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args(argv)
    config = DataAnalysisRunnerConfig.model_validate_json(_read_file(args.config, 65536))
    bootstrap = (
        "import sys; from bashgym.campaigns.data_analysis_runner import _run_child; "
        "_run_child(*sys.argv[1:])"
    )
    run_evaluation_process(
        [
            sys.executable,
            "-c",
            bootstrap,
            *(
                str(path)
                for path in (args.context, args.model_dir, args.dataset, args.output, args.config)
            ),
        ],
        timeout=config.max_seconds,
    )
    result = AutoResearchEvaluationEvidence.model_validate_json(
        _read_file(args.output, MAX_AUTORESEARCH_EVALUATION_BYTES)
    )
    summary = result.slice_metrics["data_analysis_benchmark"]
    if not summary["complete"]:
        return 2
    return 0 if summary["scope"] == "development" else 3


if __name__ == "__main__":
    raise SystemExit(main())
