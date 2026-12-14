"""SmolDataEnvs evaluator ABI and evidence tests; no model or container execution."""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from bashgym.campaigns import data_analysis_runner as runner
from bashgym.campaigns.autoresearch_evidence import (
    AutoResearchEvaluationContext,
    AutoResearchEvaluationEvidence,
    evaluation_context_bytes,
)
from bashgym.datasets import data_analysis_benchmarks as dab

DATA = b"a,b\n1,2\n"


def _row(task_id, tier):
    return {
        "task_id": task_id,
        "question": "What is the answer?",
        "answer": "42",
        "reward_mode": "numeric",
        "atol": 0.0,
        "rtol": 0.0,
        "difficulty_tier": tier,
        "hf_bucket": dab.SMOLDATAENVS_BUCKET,
        "bucket_prefix": "owner__data",
        "files": ["table.csv"],
    }


@pytest.fixture
def inputs(tmp_path):
    data_root = tmp_path / "data"
    (data_root / "owner__data").mkdir(parents=True)
    (data_root / "owner__data" / "table.csv").write_bytes(DATA)
    config = dict(
        schema_version="data_analysis_config.v1",
        scope="smoke",
        split="test",
        source=dab.SMOLDATAENVS_SOURCE,
        revision=dab.SMOLDATAENVS_REVISION,
        expected_task_count=3,
        primary_metric="pass_fraction",
        sandbox_image="python@sha256:" + "a" * 64,
        data_root=str(data_root),
        max_input_tokens=4096,
        max_new_tokens=1024,
        generation_timeout_seconds=60,
        program_timeout_seconds=90,
        sandbox_memory_limit="8g",
        sandbox_cpu_limit=2.0,
        dtype="float32",
        device="cpu",
        seed=7,
        chat_template_kwargs={"enable_thinking": False},
        math_verify=False,
        max_seconds=600,
    )
    rows = [
        _row(task_id, tier) for task_id, tier in (("t/0", "easy"), ("t/1", "hard"), ("t/2", "hard"))
    ]
    prepared = dab.prepare_smoldataenvs(
        rows,
        task_ids=[row["task_id"] for row in rows],
        split="test",
        staged_files={
            "owner__data": [
                {"path": "table.csv", "size": len(DATA), "sha256": hashlib.sha256(DATA).hexdigest()}
            ]
        },
    )
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in prepared.tasks), encoding="utf-8")
    context = AutoResearchEvaluationContext(
        workspace_id="workspace",
        campaign_id="campaign",
        study_id="study",
        action_id="action",
        attempt_id="attempt",
        candidate_digest="a" * 64,
        evaluation_suite_id="suite",
        evaluation_code_digest="b" * 64,
        dataset_version_id="data",
        dataset_content_digest=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        evaluated_model_manifest_digest="c" * 64,
    )
    context_path = tmp_path / "autoresearch_evaluation_context.json"
    context_path.write_bytes(evaluation_context_bytes(context))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"fixture only")
    return dict(
        context_path=context_path,
        model_directory=model,
        dataset_path=dataset,
        output_path=tmp_path / "autoresearch_evaluation.json",
        config_path=config_path,
    )


def _config(inputs):
    return runner.DataAnalysisRunnerConfig.model_validate_json(inputs["config_path"].read_bytes())


def _task(inputs, index=0):
    return runner.DataAnalysisTask.model_validate_json(
        inputs["dataset_path"].read_bytes().splitlines()[index]
    )


def test_extract_code_uses_last_fenced_block_and_falls_back_to_text():
    text = "```python\nprint(1)\n```\nthen\n```py\nprint(2)\n```"
    assert runner.extract_code(text) == "print(2)"
    assert runner.extract_code("print(3)") == "print(3)"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('echo -n "2.14" > answer.txt', True),
        ("2.14 > answer.txt", True),
        ("cat x | head", True),
        (">50K", False),
        ("> 2 Years", False),
        ("2.14", False),
        ("", False),
    ],
)
def test_command_shaped_answers_match_upstream(answer, expected):
    assert runner.looks_like_a_command(answer) is expected


def test_fixed_denominator_tiers_and_evidence(inputs):
    seen = []
    outcomes = iter(
        [("passed", "42", "numeric"), ("failed", "41", "miss"), ("passed", "42", "exact")]
    )
    result = runner.run(
        **inputs,
        complete=lambda messages: seen.append(messages) or "```python\nprint(42)\n```",
        evaluate=lambda *args: next(outcomes),
    )
    parsed = AutoResearchEvaluationEvidence.model_validate_json(inputs["output_path"].read_bytes())
    assert parsed == result
    assert parsed.metrics == {"pass_fraction": 2 / 3}
    assert seen[0][0]["role"] == "system" and "42" not in json.dumps(seen[0])
    summary = parsed.slice_metrics["data_analysis_benchmark"]
    assert summary["passed"] == 2 and summary["failed"] == 1 and summary["complete"]
    assert summary["tiers"] == {
        "easy": {"tasks": 1, "passed": 1},
        "hard": {"tasks": 2, "passed": 1},
    }
    artifact = inputs["output_path"].with_name("data_analysis_task_results.json").read_bytes()
    assert hashlib.sha256(artifact).hexdigest() == summary["task_results_sha256"]
    tasks = json.loads(artifact)["tasks"]
    assert tasks[1] == {
        "task_id": "t/1",
        "status": "failed",
        "prediction": "41",
        "grade_method": "miss",
    }


def test_infrastructure_error_aborts_without_dropping_tasks(inputs):
    def evaluate(*args):
        raise RuntimeError("private Docker detail")

    result = runner.run(**inputs, complete=lambda m: "print(1)", evaluate=evaluate)
    summary = result.slice_metrics["data_analysis_benchmark"]
    assert summary["infrastructure_error"] == 1 and summary["not_run"] == 2
    assert not summary["complete"]
    assert "private" not in inputs["output_path"].read_text()


def test_modified_staged_data_is_rejected_before_generation(inputs):
    data = _config(inputs).data_root
    (runner.Path(data) / "owner__data" / "table.csv").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="data_analysis_data_digest_mismatch"):
        runner.run(**inputs, complete=lambda m: pytest.fail("must not generate"))
    assert not inputs["output_path"].exists()


def test_extra_staged_files_are_rejected(inputs):
    data = _config(inputs).data_root
    (runner.Path(data) / "owner__data" / "extra.csv").write_bytes(b"x")
    with pytest.raises(ValueError, match="data_analysis_data_files_mismatch"):
        runner.run(**inputs, complete=lambda m: pytest.fail("must not generate"))


class _Episode:
    def __init__(self, captured, report, **observation):
        self.captured, self.report, self.observation = captured, report, observation

    def __call__(self, spec, *, image, memory_limit, cpu_limit, read_only_mounts):
        from bashgym.environments.docker_coding import _validate_environment

        _validate_environment(spec)
        self.captured.update(
            spec=spec,
            image=image,
            memory_limit=memory_limit,
            cpu_limit=cpu_limit,
            mounts=read_only_mounts,
        )
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.captured["closed"] = True

    def tampered(self):
        return False

    def run(self, command, *, verifier):
        assert verifier and command == "python -I /workspace/verify.py"
        values = dict(timeout=False, blocked=False, exit_code=0, stdout=json.dumps(self.report))
        values.update(self.observation)
        return SimpleNamespace(**values)


def _report(last_line, *, timed_out=False, exit_code=0):
    return {
        "schema_version": "bashgym.data_analysis_program.v1",
        "last_line": last_line,
        "exit_code": None if timed_out else exit_code,
        "timed_out": timed_out,
    }


@pytest.mark.parametrize(
    ("last_line", "expected"),
    [("42.0", ("passed", "42.0", "numeric")), ("41", ("failed", "41", "miss"))],
)
def test_docker_boundary_grades_on_host_without_gold_in_sandbox(
    inputs, monkeypatch, last_line, expected
):
    captured = {}
    monkeypatch.setattr(runner, "DockerCodingEpisode", _Episode(captured, _report(last_line)))
    config, task = _config(inputs), _task(inputs)
    assert runner.evaluate_task(task, "```python\nprint(6 * 7)\n```", config) == expected
    spec = captured["spec"]
    assert spec.files["solve.py"] == "print(6 * 7)"
    assert "90" in spec.files["verify.py"] and "/home/user/input" in spec.files["verify.py"]
    assert task.answer not in json.dumps(spec.files)
    assert captured["memory_limit"] == "8g" and captured["cpu_limit"] == 2.0
    assert set(captured["mounts"]) == {"/home/user/input"}
    assert captured["closed"]


def test_program_timeout_still_grades_partial_output(inputs, monkeypatch):
    monkeypatch.setattr(runner, "DockerCodingEpisode", _Episode({}, _report("42", timed_out=True)))
    status, prediction, method = runner.evaluate_task(_task(inputs), "print(42)", _config(inputs))
    assert (status, prediction) == ("passed", "42")


def test_syntax_error_and_command_answers_fail_without_or_after_sandbox(inputs, monkeypatch):
    monkeypatch.setattr(
        runner, "DockerCodingEpisode", lambda *a, **k: pytest.fail("must not start Docker")
    )
    assert runner.evaluate_task(_task(inputs), "def (:", _config(inputs)) == (
        "failed",
        "",
        "syntax_error",
    )
    monkeypatch.setattr(
        runner, "DockerCodingEpisode", _Episode({}, _report('echo "42" > answer.txt'))
    )
    assert runner.evaluate_task(_task(inputs), "print(1)", _config(inputs))[2] == "command_answer"


@pytest.mark.parametrize(
    "observation",
    [{"timeout": True}, {"blocked": True}, {"exit_code": 1}, {"stdout": "not json"}],
)
def test_sandbox_failures_are_infrastructure_errors(inputs, monkeypatch, observation):
    monkeypatch.setattr(runner, "DockerCodingEpisode", _Episode({}, _report("42"), **observation))
    assert runner.evaluate_task(_task(inputs), "print(42)", _config(inputs))[0] == (
        "infrastructure_error"
    )


def test_chat_completion_applies_template_with_configured_kwargs(inputs, monkeypatch):
    calls = {}

    class Tensor:
        shape = (1, 4)

        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls["template"] = (messages, kwargs)
            return {"input_ids": Tensor(), "attention_mask": Tensor()}

        def decode(self, tokens, **kwargs):
            return "print(1)"

    class Sequences:
        def __getitem__(self, key):
            return [1]

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return SimpleNamespace(sequences=Sequences())

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(float32="float32", inference_mode=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: Model()),
            set_seed=lambda seed: None,
        ),
    )
    messages = [{"role": "user", "content": "q"}]
    assert runner.ChatCompletion(inputs["model_directory"], _config(inputs))(messages) == "print(1)"
    rendered, kwargs = calls["template"]
    assert rendered == messages
    assert kwargs["add_generation_prompt"] and kwargs["return_dict"]
    assert kwargs["enable_thinking"] is False
    assert calls["generate"]["do_sample"] is False


@pytest.mark.parametrize("scope,exit_code", [("smoke", 3), ("development", 0)])
def test_worker_cli_abi(inputs, monkeypatch, scope, exit_code):
    config = json.loads(inputs["config_path"].read_text())
    config["scope"] = scope
    inputs["config_path"].write_text(json.dumps(config))
    monkeypatch.setattr(
        runner, "run_evaluation_process", lambda argv, **kwargs: runner._run_child(*argv[3:])
    )
    monkeypatch.setattr(runner, "ChatCompletion", lambda *args: lambda messages: "print(42)")
    monkeypatch.setattr(runner, "evaluate_task", lambda *args: ("passed", "42", "numeric"))
    argv = []
    for flag, key in (
        ("context", "context_path"),
        ("model-dir", "model_directory"),
        ("dataset", "dataset_path"),
        ("output", "output_path"),
        ("config", "config_path"),
    ):
        argv += ["--" + flag, str(inputs[key])]
    assert runner.main(argv) == exit_code
