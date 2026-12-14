# Data-analysis benchmark campaigns (SmolDataEnvs)

Evaluate a pinned checkpoint on SmolDataEnvs data-analysis tasks, change one
thing, and evaluate the candidate on the identical suite. Each task gives the
model a question about real Kaggle data; the model writes one Python program and
the last line it prints is graded against a gold answer. The source is
[FineEnvs/SmolDataEnvs](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs)
(MIT): 5,000 train, 250 test and 144 eval tasks.

This path measures single-program data-analysis accuracy. It is not a
multi-turn agent evaluation and does not certify reward integrity against an
adversarial policy.

## Prepare fixed inputs

`bashgym.datasets.data_analysis_benchmarks` provides:

- `stage_bucket_prefixes`: downloads whole task-data folders from the Hub bucket
  that holds the Kaggle files. Buckets have no revisions, so it returns a
  manifest with each file's size and SHA-256. Only paths under `<prefix>/` are
  staged; the bucket listing itself matches by string prefix. Requires a
  `huggingface_hub` with bucket support (verified with 1.16.1).
- `prepare_smoldataenvs`: pure projection of selected rows at the pinned dataset
  revision. It builds the upstream chat prompt, carries the gold answer and
  tolerances for host-side grading, and embeds the staged file manifest.
  Canaries are gold-printing programs, returned separately.

The test split's data is about 3.8 GB across 122 folders; the eval split is
about 8.4 GB. Keep the `eval` split sealed for confirmation and use `test` as
the development suite. Serialize prepared tasks with
`coding_benchmarks.encode_jsonl` and register the exact bytes.

## Sandbox image

`sandbox-images/smoldataenvs` builds an offline image whose analysis packages
match the FineEnvs reference sandbox (pandas 3.0.3, numpy 2.4.6, scikit-learn
1.9.0, statsmodels 0.14.6 and their dependencies). The base image is pinned by
its multi-arch digest, so the same Dockerfile builds on amd64 and arm64. Build
it on the evaluation host and pin the resulting image digest in the runner
configuration; the runner never pulls images.

## Register the evaluation runner

`bashgym.campaigns.data_analysis_runner` accepts the evaluator ABI:

```text
--context <evaluation-context.json>
--model-dir <full-local-checkpoint>
--dataset <fixed-tasks.jsonl>
--output <autoresearch_evaluation.json>
--config <data-analysis-runner.json>
```

Configure every field in `DataAnalysisRunnerConfig`, including the absolute
`data_root` holding the staged folders, the pinned sandbox image, sandbox
memory and CPU limits, the per-program timeout, chat-template arguments (for
example `{"enable_thinking": false}`) and whether the math-verify grading tier
is enabled. With `math_verify: true` the evaluation host must have
`math-verify` installed; grading never silently skips that tier.

Before generating anything, the runner checks the dataset digest, task count,
provenance, and that every data folder contains exactly the pinned files with
matching SHA-256 values. For each task it:

1. renders the chat prompt with the model's own template and decodes greedily;
2. takes the last fenced Python block, or the whole text when unfenced;
3. runs the program in Docker with the data mounted read-only at
   `/home/user/input`, no network, and the configured limits;
4. grades the last printed line on the host with the vendored SmolDataEnvs
   grader. The gold answer never enters the sandbox.

A program that fails to compile, prints nothing, or prints a shell-command-like
answer scores zero. A program that exceeds its timeout is graded on whatever it
printed, as upstream does. A sandbox or report failure stops the evaluation and
marks it incomplete instead of shrinking the denominator; smoke scope exits 3.

The worker profile must collect `autoresearch_evaluation.json` and
`data_analysis_task_results.json`. The evidence reports the pass fraction,
outcome counts and per-difficulty-tier results; the task-results file records
each prediction and grading tier and is hash-bound into the evidence.

## Validate

Validate in increasing cost order: unit tests, a sandbox run of the reference
canaries (every gold program must pass and a wrong program must fail), a
baseline evaluation, then the published FineEnvs checkpoints through the same
runner as a calibration check against their reported results.
