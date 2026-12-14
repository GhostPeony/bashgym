# BashGym

BashGym runs repeatable model-training and evaluation experiments through an
AI coding agent.

The researcher states an objective. Codex, Cursor, Claude, or another agent
evaluates the starting model, inspects failures, makes a declared change to the
data or training process, runs a candidate, compares it with the current
reference, and continues while the evidence supports another experiment.
BashGym executes and records those experiments so the loop can be inspected and
resumed.

[![Interactive diagram of the BashGym AutoResearch loop](docs/assets/autoresearch-architecture.png)](https://ghostpeony.github.io/bashgym/autoresearch-architecture.html)

[Open the interactive architecture](https://ghostpeony.github.io/bashgym/autoresearch-architecture.html) to
explore the experiment loop, training methods, agent integrations, and
baseline-versus-candidate comparisons. The same standalone page is also
[included in the repository](docs/autoresearch-architecture.html) for offline use.

## AutoResearch loop

```text
research objective + fixed held-out evaluation
                        │
                        ▼
                 evaluate baseline
                        │
                        ▼
inspect failures → revise data, recipe, reward, evaluator, or code
                        │
                        ▼
                train one candidate
                        │
                        ▼
evaluate on the same tasks → compare metrics and regressions
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
        next experiment      stop and report
```

The host agent owns hypothesis formation and scientific judgment. BashGym
owns the experiment mechanics: model and dataset identity, stage scheduling,
attempts, retries, evaluation records, candidate comparisons, stopping rules,
and reports.

A completed real result enters the record only through the evaluator's sealed
output. The agent submits proposals but cannot record its own score, and keep or
discard is computed from the rule fixed before Start.

## What an agent can do

BashGym exposes a small research command surface under `bashgym research`:

| Command            | Purpose                                                                                               |
| ------------------ | ----------------------------------------------------------------------------------------------------- |
| `prepare`          | Resume guided preparation without starting compute.                                                   |
| `onboard`          | Plan or apply one resumable setup contract; stops at `READY`.                                         |
| `state`            | Read the objective, current experiment, latest comparison, finding, next action, and resume identity. |
| `wait`             | Wait up to 55 seconds for durable progress or the next agent action.                                  |
| `start`            | Start an explicitly prepared campaign.                                                                |
| `submit-iteration` | Submit one baseline, candidate, or diagnostic iteration.                                              |
| `failures`         | Compare bounded evaluator-authored failure categories.                                                |
| `context`          | Collect bounded paper and repository citations for one proposal.                                      |
| `clone-study`      | Prefill a new proposal from a persisted study and report the diff.                                    |
| `conclude-family`  | Record an evidence-bound conclusion for one completed hypothesis family.                              |
| `report`           | Request reproducible report artifacts.                                                                |

The agent keeps using its native goal, plan, editor, terminal, browser, tasks,
and subagents. It uses the evidence from `research state` to submit a baseline
or a candidate. A candidate is labeled `controlled` when it changes exactly one
declared scientific path, or `exploratory` when it changes a declared bundle of
2–16 paths.

`research context` searches through Firecrawl: the local CLI when it is
installed, otherwise the HTTP API when a key is configured. Retrieved sources
inform a proposal; they are never evaluation evidence.

Every command except `onboard` is also available as a `research_*` MCP tool from
a stdio server:

```bash
python -m bashgym.mcp.campaign_server \
  --workspace-id <workspace> \
  --credential-ref <secret-store-key> \
  --agent <agent-name>
```

Install the reviewed Agent Skills bundle for the host you use:

```bash
bashgym operator skills install --host codex
bashgym operator skills check --host codex

# Claude Code
bashgym operator skills install --host claude

# Hermes
bashgym operator skills install --host hermes

# Project-local Agent Skills, including Cursor-compatible discovery
bashgym operator skills install --host agents
```

Installing a skill does not start an experiment or replace the agent's own
planning tools.

## Browser and headless setup

The research studio is a browser interface served by the BashGym API. It does
not need Electron. Its Home, Setup, Experiments, and Resources views cover
preparation, proposal authoring, the experiment journal, evidence, and resume.

No release wheel is published yet. Build one that includes the browser assets
from a clone, using [uv](https://docs.astral.sh/uv/):

```bash
cd frontend
npm ci
npm run web:build
cd ..
uv build --wheel
python -m pip install dist/bashgym-<version>-py3-none-any.whl

bashgym init --agent-host codex   # or hermes, claude
bashgym doctor --json
```

`init` reports a browser address and a short-lived, single-use pairing code.
The browser and the skills share the same saved preparation draft. The research
agent's provider and the learner checkpoint remain separate selections.

See the [research studio guide](docs/RESEARCH_STUDIO.md) for readiness checks,
optional NeMo Data Designer, installation boundaries and remaining live gates.
The [bounded coding benchmark path](docs/training/coding-benchmarks.md) connects
pinned function-completion evaluations and a small SFT intervention to the
existing campaign worker. The [data-analysis benchmark path](docs/training/data-analysis-benchmarks.md)
adds a SmolDataEnvs evaluator with hash-pinned task data and an offline sandbox;
it has been tested with reference-answer canaries, not yet run in a campaign.
Preparation and fixture checks do not establish a model quality improvement.

## Models, datasets, and methods

A campaign binds the exact model, dataset, evaluator, and installed stage
programs selected by the researcher. BashGym does not choose or download a
model implicitly.

Training data may be:

- a researcher-provided dataset;
- verified agent or tool-use traces;
- chosen/rejected preference pairs;
- generated examples that pass validation and decontamination;
- executable environment tasks with deterministic verification.

The direct trainer implements:

| Method                  | Use it when                                                             |
| ----------------------- | ----------------------------------------------------------------------- |
| SFT                     | You have verified prompt and target-response examples.                  |
| DPO                     | You have preferred and rejected responses for the same prompt.          |
| GRPO                    | You can sample response groups and score them with a useful reward.     |
| RLVR                    | Task completion can be checked with deterministic verification.         |
| Teacher-output training | A teacher can produce verified targets for an SFT dataset.              |
| Session distillation    | You want to learn from localized mistakes and recovery hints in traces. |

AutoResearch runs the training method provided by its registered stage
program. The existence of a method in the direct trainer does not automatically
make it available to every campaign installation.

The current direct `distillation` generator is an offline teacher-output/SFT
compatibility path; it does not yet prove logit distillation with a wired
teacher KL loss. The [training strategy guide](docs/training/strategy-guide.md)
records that boundary.

## Evaluation and comparison

Every candidate is evaluated against the same held-out suite used for the
baseline. The keep/discard decision uses the configured primary metric and the
protected metrics declared before Start.

`bashgym/eval` also contains standalone utilities for held-out task success,
pass@k, regression checks, and release gates. They produce evidence the agent
can read. They are not all part of the campaign keep/discard decision.

The Canvas, the AutoResearch view, and the research studio render the same
campaign state, including current work, history, metrics, failures, decisions,
and artifact references. The studio's proposal editor submits through the same
validated route the agent uses. None of these views selects the next
experiment.

## Install

Requirements:

- Python 3.10 or newer;
- Node.js 22 LTS or newer for the frontend;
- a compatible Python/PyTorch/trainer environment for real training.

```bash
git clone https://github.com/GhostPeony/bashgym.git
cd bashgym

python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

python -m pip install -e .
python -m pip install -e ".[training]"  # when this checkout runs training

cd frontend
npm ci
cd ..
```

Copy `.env.example` to `.env` and add only the credentials required by the
features you select.

Start the application:

```bash
# Windows
.\dev.ps1

# macOS/Linux
./dev.sh
```

Or run the two processes separately:

```bash
python run_backend.py
cd frontend && npm run dev
```

The API serves generated OpenAPI documentation at
`http://localhost:8003/api/docs`.

## Start an experiment

First verify the installed command and inspect the registered experiment
context:

```bash
bashgym --help
bashgym research prepare --help
```

Preparation discovers registered model, data, evaluation, training, and
execution choices. Start without a session ID, save the returned `session_id`,
then pass it back to resume that exact setup session:

```bash
bashgym research prepare \
  --workspace-id <workspace> \
  --credential-ref <secret-store-key> \
  --json

bashgym research prepare \
  --workspace-id <workspace> \
  --session-id <returned-session-id> \
  --credential-ref <secret-store-key> \
  --json
```

Once those choices are exact, use a reviewed local onboarding contract to
preview the complete preparation, then apply the same contract:

```bash
bashgym research onboard --contract <onboarding.json> --json
bashgym research onboard --contract <onboarding.json> --apply --json
```

The onboarding contract must explicitly choose `max_attempts`, `budget_unit`,
`max_total_cost`, and `minimum_improvement`. Attempts include the fixed baseline
and candidate experiments. The selected values must fit inside the installed
template's approved ceilings; BashGym does not silently choose them.

The apply command can register or acquire the exact model on the selected
execution target, activate the installation, start the resident API and worker,
sync the registered bindings, complete guided setup, and create one `READY`
campaign. It is resumable and stops before `research start`.

Inspect that `READY` campaign with `research state`, present its exact contract,
and wait for a later explicit Start. The same state and wait commands continue
the agent after Start:

```bash
bashgym research state \
  --workspace-id <workspace> \
  --credential-ref <secret-store-key> \
  --campaign <campaign-id> \
  --json

bashgym research wait --help
bashgym research submit-iteration --help
bashgym research failures --help
bashgym research clone-study --help
bashgym research conclude-family --help
bashgym research report --help
```

The state response distinguishes two kinds of evidence. Passive diagnostics
such as fixed-suite failure categories, checkpoint trajectories, deterministic
data-quality summaries, and recorded training metrics are derived from work
that already ran. A budgeted diagnostic action is a separate experiment used
only when a decision-relevant measurement is still missing. When an optional
diagnostic runner is installed, `diagnostic_capabilities` reports its exact
runner identity, limits, evidence sources, and measurement names. The agent may
still propose a new bounded probe outside that matrix; the runner must report
it as unsupported rather than BashGym silently choosing another experiment.

BashGym also ships an optional aggregate diagnostic runner for five common
questions: fixed-budget plasticity, reward-integrity canaries, preference-data
integrity, fixed-suite teacher-versus-student gaps, and paired session-recovery
lift. It derives measurements from already-produced immutable summaries; it
does not read raw rows, run teacher inference, or invent a probe. Activation
pins those summaries and a separate diagnostic reservation. An installation
may instead pin its own runner when a question requires executable
measurements that the built-in runner cannot provide.

The exact setup, proposal file, start, resume, and report commands are in the
[AutoResearch campaign guide](docs/training/autoresearch-campaign.md).

Before Start, define what each evaluation signal means. Choose one primary
objective, declare only genuinely non-negotiable metrics as protected gates
with explicit regression tolerances, retain other metrics and error slices as
informational evidence, and state whether the hypothesis needs repeated seeds
or robustness variants. A regression in an informational metric is a tradeoff,
not automatically a failed experiment. BashGym reserves failure for invalid or
unverifiable execution and predeclared protected-gate breaches; completed
results can instead be clear improvements, acceptable tradeoffs, mixed
evidence, or no demonstrated gain.

For a single known training job instead of a repeated experiment loop, use:

```bash
bashgym training plan --help
bashgym training start --help
```

## Other parts of the repository

AutoResearch is one subsystem. The repository also contains the code that
produces its inputs and the tools for work outside a campaign:

| Area               | Code                                                                                                                                                                                                  | Entry point            |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Trace capture      | `bashgym/trace_capture/`: capture adapters for Claude Code, Codex, Copilot CLI, Gemini CLI, and OpenCode; history importers for Claude Code, Copilot, Gemini, OpenCode, ChatGPT, Hermes, and MCP logs | API and desktop app    |
| Data generation    | `bashgym/factory/`: trace processing and Data Designer pipelines                                                                                                                                      | `bashgym designer`     |
| Direct training    | `bashgym/gym/`: one known model, dataset, and recipe                                                                                                                                                  | `bashgym training`     |
| Executable tasks   | `bashgym/environments/`: sandboxed coding tasks and NeMo Gym bundle export                                                                                                                            | `bashgym environments` |
| Experiment history | `bashgym/ledger/`: project-isolated record of training and evaluation runs                                                                                                                            | `bashgym ledger`       |
| Compute planning   | `bashgym/compute/`: dry-run planning for local, SSH, and cloud GPU targets                                                                                                                            | `bashgym compute`      |

Run `bashgym manifest` for the full agent-readable command map.

## Current architecture boundaries

- Real campaign stages (data build, training, and evaluation) run as pinned
  programs through the registered SSH stage adapter. A deterministic `fake`
  executor exists for wiring tests. Other executor kinds can register through
  the `bashgym.campaign_executors` entry-point group for worker dispatch, but
  proposal validation accepts only built-in kinds today. The direct trainer is
  a separate execution path.
- BashGym does not contain a second resident planner that invents hypotheses;
  the connected coding agent performs that reasoning.
- Campaign keep/discard requires the configured primary metric to clear its
  improvement threshold and every configured protected metric to remain within
  its allowed regression. Informational regressions and standalone diagnostics
  remain visible to the agent but are not silently converted into hard gates.
- A campaign data build can run an agent-authored Data Designer recipe through
  an installed runner. `bashgym/gym/autoresearch.py` is an older in-process
  search module and is not part of the campaign path.
- `tests/campaigns/test_autoresearch_discovery_loop.py` exercises scheduling,
  evaluation, comparison, repetition, stopping, and reporting with the `fake`
  executor. It is orchestration evidence, not evidence that a model improved.
- Planning and smoke commands prove a contract or integration path, not model
  improvement.

See [BashGym architecture](docs/PLATFORM_OVERVIEW.md) for the code-level path and
the current simplification priorities.

## Documentation

- [Architecture](docs/PLATFORM_OVERVIEW.md) — executable components, boundaries, and data flow.
- [Getting started](docs/GETTING_STARTED.md) — install, then the AutoResearch and direct-training paths.
- [Research studio](docs/RESEARCH_STUDIO.md) — browser setup, readiness checks, and open live-validation gates.
- [AutoResearch campaigns](docs/training/autoresearch-campaign.md) — exact preparation, iteration, resume, and report commands.
- [Coding benchmarks](docs/training/coding-benchmarks.md) — pinned function-completion evaluation and a bounded SFT runner.
- [Data-analysis benchmarks](docs/training/data-analysis-benchmarks.md) — SmolDataEnvs evaluation in an offline sandbox.
- [Training data](docs/TRAINING_DATA_GUIDE.md) — formats, curation, traces, and generated data.
- [Training strategy](docs/training/strategy-guide.md) — SFT, DPO, GRPO/RLVR, distillation, and evaluation requirements.
- [Metrics runbook](docs/training/metrics-runbook.md) — interpret losses, rewards, pass@k, and regressions.
- [Frontend design](docs/FRONTEND_DESIGN_GUIDELINES.md) — UI tokens and component patterns.

Specialist references:
[TMax terminal-RL recipe](docs/training/tmax-terminal-rl-recipe.md),
[session distillation](docs/training/session-distillation.md),
[world-model diagnostics](docs/training/world-models.md), and the
[training glossary](docs/training/glossary.md).

## Project structure

```text
bashgym/
  api/                 FastAPI routes and request boundaries
  campaigns/           AutoResearch state, scheduling, workers, evidence, reports
  datasets/            dataset validation, decontamination, and benchmark preparation
  environments/        sandboxed executable tasks and graders
  eval/                held-out, pass@k, regression, and release evaluation
  factory/             trace processing and data generation
  gym/                 direct SFT, DPO, GRPO/RLVR, and distillation training
  ledger/              project-isolated experiment history
  mcp/                 agent-facing research tools
  preferences/         preference and reward-data validation
  trace_capture/       agent session capture and history importers
frontend/
  src/components/      Canvas, AutoResearch, research studio, training, data, and evaluation views
assistant/workspace/skills/
                       portable BashGym Agent Skills
sandbox-images/        Dockerfile for the offline data-analysis sandbox
examples/              small AutoResearch smoke inputs
tests/                 unit and integration tests
```

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check bashgym tests
python -m black --check bashgym tests

cd frontend
npm run typecheck
npm test
npm run web:build
```

## License

MIT
