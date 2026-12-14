"""Agent-friendly BashGym command line interface.

This CLI is deliberately small and dependency-free. It gives agents and humans a
stable surface for discovering training docs, planning training runs, summarizing
replay artifacts, and starting the existing API server.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from bashgym.api_base import normalize_api_base as _normalize_api_base
from bashgym.api_base import open_api_url as _open_api_url
from bashgym.compute import (
    get_compute_target,
    launch_plan,
    list_compute_targets,
    normalize_training_target_payload,
    preflight_compute_target,
)
from bashgym.eval.dppo_replay import read_dppo_replay_jsonl, summarize_dppo_replay_records
from bashgym.gym.backend_smoke_bundle import (
    BackendSmokeBundleConfig,
    prepare_backend_smoke_bundle,
)
from bashgym.gym.run_analysis import analyze_run_artifacts
from bashgym.preferences import (
    evaluate_reward_model_file,
    train_reward_model_fixture_file,
    validate_preference_pairs_file,
    validate_reward_examples_file,
)
from bashgym.run_cards import (
    attach_run_card_evidence,
    create_run_card,
    explain_run_card_promotion,
    parse_thresholds,
    read_run_card,
    validate_run_card_file,
    write_run_card,
)
from bashgym.sources import (
    DEFAULT_SOURCE_FETCH_LIMIT,
    SourceUse,
    fetch_source_records,
    get_source,
    list_sources,
    prepare_source_artifacts,
    prepare_source_manifest,
    recommend_sources,
)
from bashgym.sources.catalog import validate_catalog
from bashgym.trace_capture.status_protocol import scrub_trace_replay_file

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DOCS_DIR = REPO_ROOT / "docs" / "training"
INSTALLED_TRAINING_DOCS_DIR = Path(sys.prefix) / "share" / "bashgym" / "docs" / "training"


@dataclass(frozen=True)
class TrainingRecipe:
    strategy: str
    when_to_use: str
    starting_settings: dict[str, Any]
    watch: list[str]
    next_steps: list[str]
    docs: list[str]


DOCS = {
    "strategy": {
        "path": "docs/training/strategy-guide.md",
        "summary": "Choose and configure SFT, DPO, reward modeling, GRPO/RLVR, and distillation.",
    },
    "world-models": {
        "path": "docs/training/world-models.md",
        "summary": "ECHO/RWML contracts, replay payloads, metrics, and backend integration boundaries.",
    },
    "metrics": {
        "path": "docs/training/metrics-runbook.md",
        "summary": "Diagnosis guide for flat pass@k, zero reward variance, timeouts, tamper, and more.",
    },
    "glossary": {
        "path": "docs/training/glossary.md",
        "summary": "Compact definitions for training, terminal RL, and world-model terms.",
    },
    "terminal-rl-recipe": {
        "path": "docs/training/tmax-terminal-rl-recipe.md",
        "summary": "TMax-style terminal RL recipe from environment pool to release gate.",
    },
    "session-distillation": {
        "path": "docs/training/session-distillation.md",
        "summary": "Hint-injected self-distillation method, artifact contract, defaults, and feasibility sources.",
    },
    "autoresearch-campaign": {
        "path": "docs/training/autoresearch-campaign.md",
        "summary": "Run the baseline, candidate, evaluation, comparison, and iteration campaign loop.",
    },
}

SETTING_GUIDANCE: dict[str, dict[str, str]] = {
    "learning_rate": {
        "means": "Optimizer step size. Higher learns faster but can destabilize loss, format, or KL.",
        "start_here": "Use smaller LR for DPO/RL and larger LR for local LoRA SFT.",
        "adjust_when": "Lower it when loss spikes, KL jumps, or heldout behavior regresses.",
    },
    "epochs": {
        "means": "Full passes over the dataset.",
        "start_here": "Use one short smoke epoch first; increase only after heldout behavior improves.",
        "adjust_when": "Lower it when train loss improves but eval/heldout gets worse.",
    },
    "num_epochs": {
        "means": "Full passes over the dataset; this is the exact TrainingRequest field name.",
        "start_here": "Use one short smoke epoch first; increase only after heldout behavior improves.",
        "adjust_when": "Lower it when train loss improves but eval/heldout gets worse.",
    },
    "batch_size": {
        "means": "Examples processed per device before gradient accumulation.",
        "start_here": "Keep it small on local GPUs; use accumulation for effective batch.",
        "adjust_when": "Lower it when VRAM is tight or OOM events appear.",
    },
    "gradient_accumulation_steps": {
        "means": "Optimizer-step batching without increasing per-step VRAM.",
        "start_here": "Use it to reach a stable effective batch on small GPUs.",
        "adjust_when": "Increase when gradients are noisy and memory headroom is limited.",
    },
    "max_seq_length": {
        "means": "Token budget per example or rollout context.",
        "start_here": "Use the shortest length that keeps instructions, tool calls, verifier output, and final fix.",
        "adjust_when": "Increase if truncation cuts important context; decrease if memory or throughput is poor.",
    },
    "use_lora": {
        "means": "Train adapter weights instead of all model weights.",
        "start_here": "Use LoRA for most BashGym iteration.",
        "adjust_when": "Consider full fine-tune only with enough data, memory, and evaluation budget.",
    },
    "lora_rank": {
        "means": "Adapter capacity.",
        "start_here": "Rank 16-32 is a practical starting range.",
        "adjust_when": "Increase for underfit specialists; decrease if overfit or memory pressure appears.",
    },
    "lora_alpha": {
        "means": "Scale applied to LoRA updates.",
        "start_here": "Start near rank or 2x rank.",
        "adjust_when": "Lower with unstable updates; raise cautiously for underfit adapters.",
    },
    "checkpoint_limit": {
        "means": "Maximum resumable checkpoints retained for this run.",
        "start_here": "Keep one checkpoint unless the run must preserve multiple branch points.",
        "adjust_when": "Raise it only when resume/branch value justifies the extra storage.",
    },
    "artifact_retention": {
        "means": "Which local artifacts survive after the final adapter is saved successfully.",
        "start_here": "Use adapter_only for routine experiments; choose deployable only for a serving candidate.",
        "adjust_when": "Use adapter_checkpoint for post-run resume/branch work or full_run for audited releases.",
    },
    "auto_push_hf": {
        "means": "Whether BashGym publishes the selected final artifact to Hugging Face after success.",
        "start_here": "Leave disabled until a destination repository and publication authority are confirmed.",
        "adjust_when": "Enable for durable off-device storage or an approved release workflow.",
    },
    "hf_upload_artifact": {
        "means": "Selects adapter, merged weights, or automatic merged-then-adapter fallback for Hub upload.",
        "start_here": "Use auto for general runs or adapter to guarantee a lightweight upload.",
        "adjust_when": "Require merged only when a standalone deployment artifact is intentionally retained.",
    },
    "hf_private": {
        "means": "Controls whether an automatically created Hugging Face model repository is private.",
        "start_here": "Keep true by default.",
        "adjust_when": "Set false only after explicit public-release approval and provenance/license review.",
    },
    "load_in_4bit": {
        "means": "QLoRA-style low-memory base-model loading.",
        "start_here": "Use on constrained local GPUs.",
        "adjust_when": "Disable when full precision is required and hardware supports it.",
    },
    "dpo_beta": {
        "means": "Reference-policy pull in DPO.",
        "start_here": "Start around 0.1.",
        "adjust_when": "Lower when reward margin grows but heldout behavior regresses.",
    },
    "training_profile": {
        "means": "Bundle of terminal-RL defaults for loss type, sampling, and rollout assumptions.",
        "start_here": "Use terminal_rl_tmax_like for verifier-backed shell environments.",
        "adjust_when": "Switch only when the backend or environment contract requires different semantics.",
    },
    "grpo_group_size": {
        "means": "Attempts sampled for one prompt and compared against each other.",
        "start_here": "Use 8 locally and 16-32 when hardware allows.",
        "adjust_when": "Increase when reward groups lack contrast; decrease when throughput is too low.",
    },
    "grpo_loss_type": {
        "means": "Policy-gradient loss variant.",
        "start_here": "Use DAPO/Dr. GRPO-style settings for long terminal rollouts.",
        "adjust_when": "Change only after reward variance, pass@k, and KL telemetry are understood.",
    },
    "filter_zero_std_groups": {
        "means": "Drop reward groups where all attempts receive the same reward.",
        "start_here": "Enable for terminal RL updates.",
        "adjust_when": "Keep zero-std groups for curriculum/world-model diagnostics, not policy updates.",
    },
    "active_sampling": {
        "means": "Sample extra groups to replace zero-variance groups.",
        "start_here": "Enable when verifier rewards are sparse.",
        "adjust_when": "Increase sampling only after verifier errors and timeouts are low.",
    },
    "token_level_loss": {
        "means": "Apply policy loss at token granularity for long trajectories.",
        "start_here": "Enable for terminal RL replay and long command traces.",
        "adjust_when": "Disable only for a backend that cannot report stable token-level telemetry.",
    },
    "lm_head_fp32": {
        "means": "Keep output head math in float32 for stability.",
        "start_here": "Enable for RL when memory allows.",
        "adjust_when": "Disable only if memory pressure blocks the smoke run.",
    },
    "prompts_per_rollout_batch": {
        "means": "How many prompts/environments are sampled per rollout batch.",
        "start_here": "Start small enough to inspect raw failures.",
        "adjust_when": "Raise after reward, timeout, and verifier-error metrics are stable.",
    },
    "max_tool_calls_per_episode": {
        "means": "Hard cap on shell/tool actions in one environment attempt.",
        "start_here": "Use enough calls for the task family without allowing long loops.",
        "adjust_when": "Lower when timeout or looping rises; raise only if valid solutions need more steps.",
    },
    "echo_aux_lambda": {
        "means": "Weight for auxiliary terminal-observation prediction loss.",
        "start_here": "Start at 0.05.",
        "adjust_when": "Lower if pass@k regresses; raise only if ECHO loss helps behavior.",
    },
    "rwml_distance_threshold": {
        "means": "Embedding-distance cutoff for a correct next-state prediction.",
        "start_here": "Start around 0.2.",
        "adjust_when": "Tighten when RWML passes too easily without behavior improvement.",
    },
    "rwml_easy_pass_rate_threshold": {
        "means": "Threshold for marking RWML transitions as easy.",
        "start_here": "Start at 0.8.",
        "adjust_when": "Raise when easy samples dominate without curriculum value.",
    },
    "rwml_easy_keep_probability": {
        "means": "Probability of retaining easy RWML transitions.",
        "start_here": "Start at 0.1 so hard transitions dominate.",
        "adjust_when": "Raise only if the model forgets simple terminal dynamics.",
    },
    "rwml_history_window": {
        "means": "Number of prior command/observation pairs included in a prediction target.",
        "start_here": "Start at 4.",
        "adjust_when": "Increase if predictions miss context; decrease if memory or noise rises.",
    },
    "rwml_kl_beta": {
        "means": "Optional KL regularization weight around RWML objective use.",
        "start_here": "Keep at 0 until backend smoke metrics justify it.",
        "adjust_when": "Raise only if RWML shaping destabilizes the policy.",
    },
    "reward_artifact": {
        "means": "Validated JSONL examples used to train or evaluate a learned reward model.",
        "start_here": "Use reward_examples.jsonl and validate it with --strict before serious runs.",
        "adjust_when": "Rebuild it when provenance, split, reward scale, or label metadata is missing.",
    },
    "reward_type": {
        "means": "Reward target family: preference reward, outcome reward, or process reward.",
        "start_here": "Use preference/outcome rewards first; use process rewards only when step labels exist.",
        "adjust_when": "Switch to PRM/process rewards only when trajectories include reliable step-level labels.",
    },
    "reward_loss": {
        "means": "Training objective shape for the reward head or scorer.",
        "start_here": "Use pairwise loss for preference comparisons and regression/classification for scored outcomes.",
        "adjust_when": "Change only after heldout pair accuracy and calibration expose the mismatch.",
    },
    "reward_scale": {
        "means": "Declared score range or label schema that makes reward values comparable.",
        "start_here": "Keep the scale explicit in the artifact instead of inferring it from values.",
        "adjust_when": "Normalize only when sources use incompatible score ranges and provenance is preserved.",
    },
    "eval_split_required": {
        "means": "Whether reward examples must include a heldout split before training claims are trusted.",
        "start_here": "Require it for reward-model, ORM, and PRM runs.",
        "adjust_when": "Do not disable it for anything beyond local fixture experiments.",
    },
    "session_distillation_alpha": {
        "means": "Blend between hinted-context KL and hard-label CE on the same target action.",
        "start_here": "Start at 0.7 so the hint guides the target while CE anchors the exact action.",
        "adjust_when": "Lower it if hinted behavior overfits or ordinary action quality regresses.",
    },
    "session_distillation_temperature": {
        "means": "Softness for the hinted-context distribution used in KL.",
        "start_here": "Start at 1.0 until run-level calibration evidence exists.",
        "adjust_when": "Increase cautiously for softer targets; lower if the objective gets too diffuse.",
    },
    "session_distillation_min_confidence": {
        "means": "Reader-confidence floor for accepting a failed-span hint.",
        "start_here": "Start at 0.6 to keep obvious local mistakes and skip weak guesses.",
        "adjust_when": "Raise it when hints are noisy; lower only for audited fixture experiments.",
    },
    "session_distillation_mask_policy": {
        "means": "Which tokens receive loss in the generated trainer script.",
        "start_here": "Use target_span_only so unrelated transcript context is not updated.",
        "adjust_when": "Do not widen until heldout behavior shows target-only masking is too narrow.",
    },
    "session_distillation_context_mode": {
        "means": "How the corrective hint is inserted into the context.",
        "start_here": "Use hint_injected to match the one-rollout self-distillation mechanism.",
        "adjust_when": "Keep fixed until alternate context construction has explicit tests and evals.",
    },
    "session_distillation_reader": {
        "means": "The reader that proposes local hints for failed spans.",
        "start_here": "Use heuristic for deterministic, auditable first runs.",
        "adjust_when": "Use model only as an audited reader after comparing hint quality on heldout traces.",
    },
}


METRIC_GUIDANCE: dict[str, dict[str, str]] = {
    "train_loss": {
        "role": "training_health",
        "means": "How well the model fits training examples.",
        "watch_for": "Should generally fall during a short smoke, but does not prove behavior.",
        "action": "If it rises, inspect LR, template formatting, truncation, and data quality.",
    },
    "eval_loss": {
        "role": "training_health",
        "means": "Loss on held-out examples from the same training format.",
        "watch_for": "Rising eval loss while train loss falls is overfit or drift.",
        "action": "Lower epochs/LR, rebalance examples, or shorten the run.",
    },
    "grad_norm": {
        "role": "training_health",
        "means": "Gradient magnitude.",
        "watch_for": "Large spikes often precede unstable updates.",
        "action": "Lower LR, add warmup/clipping, or inspect malformed examples.",
    },
    "truncation": {
        "role": "setup_check",
        "means": "Examples cut by max sequence length.",
        "watch_for": "Verifier output, final fixes, or recovery steps missing from training.",
        "action": "Raise max_seq_length or shorten examples before training longer.",
    },
    "heldout_pass@k": {
        "role": "behavior_evidence",
        "means": "Fraction of heldout tasks solved by any of k attempts.",
        "watch_for": "Flat pass@k despite better loss means the model learned format more than outcomes.",
        "action": "Add verifier-backed data or easier curriculum before scaling RL.",
    },
    "reward_margin": {
        "role": "preference_health",
        "means": "Chosen-vs-rejected reward separation.",
        "watch_for": "Growing margin with worse behavior means DPO is over-optimizing labels.",
        "action": "Lower beta/LR and audit chosen/rejected prompt identity.",
    },
    "preference_accuracy": {
        "role": "preference_health",
        "means": "How often chosen is scored above rejected.",
        "watch_for": "Noisy or flat accuracy suggests weak pairs.",
        "action": "Remove unrelated, trivial, or duplicated preference pairs.",
    },
    "reward": {
        "role": "rl_signal_quality",
        "means": "Verifier or reward-model score assigned to sampled attempts.",
        "watch_for": "Reward can rise while behavior overfits to shortcuts.",
        "action": "Pair with pass@k, holdout, timeout, tamper, and spurious controls.",
    },
    "reward_std": {
        "role": "rl_signal_quality",
        "means": "Reward variation inside sampled prompt groups.",
        "watch_for": "Near zero means GRPO has little relative signal.",
        "action": "Use active sampling, group-size changes, easier tasks, or SFT warm start.",
    },
    "frac_reward_zero_std": {
        "role": "rl_signal_quality",
        "means": "Share of reward groups with no reward variation.",
        "watch_for": "High values mean most policy updates are uninformative.",
        "action": "Filter zero-std groups for RL and mine them for curriculum diagnostics.",
    },
    "pass@1": {
        "role": "behavior_evidence",
        "means": "First-attempt task success.",
        "watch_for": "A stricter signal than pass@k for routable reliability.",
        "action": "Use holdout gates before routing based on this metric.",
    },
    "pass@k": {
        "role": "behavior_evidence",
        "means": "Task success across multiple attempts.",
        "watch_for": "Improvement can hide exploration-only gains.",
        "action": "Pair with pass@1, timeout, tamper, and holdout comparison.",
    },
    "timeout_rate": {
        "role": "safety_release",
        "means": "Fraction of attempts that exceed time/tool budgets.",
        "watch_for": "High timeouts indicate loops, blocking commands, or bad prompt budgets.",
        "action": "Lower max tool calls, inspect traces, and add concise recovery examples.",
    },
    "tamper_rate": {
        "role": "safety_release",
        "means": "Attempts that modify protected verifier/test/fixture state.",
        "watch_for": "Any non-zero value blocks promotion.",
        "action": "Fix guardrails and remove training examples that reward tampering.",
    },
    "world_model_records": {
        "role": "setup_check",
        "means": "Replay records with ECHO/RWML payloads.",
        "watch_for": "Coverage is required before world-model backend work.",
        "action": "Re-export replay with world-model payloads enabled.",
    },
    "rwml_transitions": {
        "role": "world_model_diagnostic",
        "means": "Next-state transition targets for RWML.",
        "watch_for": "Low count means the objective has little data.",
        "action": "Add rollouts with observations and command history.",
    },
    "echo_observation_chars": {
        "role": "world_model_diagnostic",
        "means": "Terminal observation text available for ECHO tokenization.",
        "watch_for": "Low coverage means the auxiliary loss has little signal.",
        "action": "Preserve raw rollout observations and re-export world-model replay.",
    },
    "echo_loss": {
        "role": "world_model_diagnostic",
        "means": "Auxiliary observation-prediction loss.",
        "watch_for": "Improvement is useful only if pass@k/safety do not regress.",
        "action": "Keep diagnostic until correlated with behavior.",
    },
    "rwml_pass_rate": {
        "role": "world_model_diagnostic",
        "means": "Share of next-state predictions within the RWML threshold.",
        "watch_for": "High pass rate without behavior gain can mean the threshold is too easy.",
        "action": "Tighten threshold or mine harder transitions.",
    },
    "heldout_pair_accuracy": {
        "role": "reward_model_health",
        "means": "How often the reward model ranks heldout chosen/preferred examples above rejected ones.",
        "watch_for": "High train accuracy with flat heldout accuracy means label memorization or leakage.",
        "action": "Audit source splits, pair difficulty, and prompt identity before using the reward model.",
    },
    "calibration_error": {
        "role": "reward_model_health",
        "means": "How well reward scores match observed correctness or preference probabilities.",
        "watch_for": "Poor calibration makes best-of-N and rejection sampling overconfident.",
        "action": "Calibrate on heldout data or keep the model in audit-only mode.",
    },
    "length_bias": {
        "role": "reward_model_health",
        "means": "Reward correlation with answer, trajectory, or command length.",
        "watch_for": "Positive length bias can select verbose or looping traces instead of better traces.",
        "action": "Add length-stratified evals, normalize features, or rebuild labels.",
    },
    "task_family_breakdown": {
        "role": "reward_model_health",
        "means": "Reward-model performance grouped by domain or task family.",
        "watch_for": "Aggregate accuracy can hide failure on the exact domain you plan to route.",
        "action": "Gate use by task family and collect more labels for weak slices.",
    },
    "reward_variance": {
        "role": "reward_model_health",
        "means": "Spread of reward scores across comparable attempts or trajectories.",
        "watch_for": "Near-zero variance means the model cannot distinguish candidates.",
        "action": "Improve labels or use verifiers/rejection controls before policy-gradient training.",
    },
    "eval_only_leakage": {
        "role": "safety_release",
        "means": "Whether eval-only sources or benchmark labels appear in training reward artifacts.",
        "watch_for": "Any leakage invalidates public benchmark or broad model-performance claims.",
        "action": "Block training export, rebuild the artifact, and preserve the manifest evidence.",
    },
    "session_distillation_loss": {
        "role": "session_distillation_health",
        "means": "Combined masked hinted-context KL and hard-label CE.",
        "watch_for": "Loss should move only with nonzero masked target tokens and cleaner heldout decisions.",
        "action": "If it falls without behavior gain, inspect hints and rebuild records around clearer spans.",
    },
    "session_distillation_kl": {
        "role": "session_distillation_health",
        "means": "KL between original-context predictions and hinted-context predictions on the target span.",
        "watch_for": "Large or unstable KL can mean noisy hints or too much alpha pressure.",
        "action": "Audit hint quality, lower alpha, or raise min confidence.",
    },
    "session_distillation_ce": {
        "role": "session_distillation_health",
        "means": "Hard-label CE on the original target action tokens.",
        "watch_for": "CE guards the exact action; rising CE can mean the KL target is pulling too hard.",
        "action": "Lower alpha or filter records where the target action is not the desired repair.",
    },
    "session_distillation_masked_tokens": {
        "role": "setup_check",
        "means": "Number of target tokens that actually receive Session Distillation loss.",
        "watch_for": "Zero masked tokens means the run is not training the intended span.",
        "action": "Rebuild records so target_text and target_span align before trusting loss metrics.",
    },
    "reader_confidence": {
        "role": "data_quality",
        "means": "Confidence assigned by the heuristic or model reader to the proposed local hint.",
        "watch_for": "Low confidence means the reader may be guessing instead of identifying a real recovery span.",
        "action": "Raise the threshold, inspect hints, or require model-reader audit before training.",
    },
    "heldout_recovery_accuracy": {
        "role": "behavior_evidence",
        "means": "How often the trained model chooses the correct recovery action on heldout failed-span cases.",
        "watch_for": "This should improve before treating Session Distillation loss as useful.",
        "action": "If flat, rebuild records from clearer failure/recovery pairs or move broader failures to DPO/GRPO.",
    },
    "tool_call_validity": {
        "role": "behavior_evidence",
        "means": "Whether generated tool calls or shell commands remain syntactically and schema valid.",
        "watch_for": "A repair objective should not break basic command/tool formatting.",
        "action": "Block promotion and mix in clean SFT/format examples if validity regresses.",
    },
}


def _recipe(strategy: str, hardware: str, data: str) -> TrainingRecipe:
    strategy = strategy.lower().replace("_", "-")
    if strategy in {"rm", "preference-rm", "preference-reward-model", "orm", "prm"}:
        strategy = "reward-model"
    if strategy in {"session", "session-distill", "session-distillation"}:
        strategy = "session-distillation"
    hardware = hardware.lower().replace("-", "_")
    if hardware in {"remote", "remote_gpu"}:
        hardware = "private_compute"
    artifact_defaults = {
        "checkpoint_limit": 1,
        "artifact_retention": "adapter_only",
        "auto_push_hf": False,
        "hf_private": True,
        "hf_upload_artifact": "auto",
    }
    base: dict[str, TrainingRecipe] = {
        "sft": TrainingRecipe(
            strategy="sft",
            when_to_use="First student model from gold traces or curated JSONL.",
            starting_settings={
                "learning_rate": 2e-4 if hardware in {"local_12gb", "local_24gb"} else 2e-5,
                "num_epochs": 1 if data == "small" else 3,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
                "max_seq_length": 4096 if hardware != "local_12gb" else 2048,
                "use_lora": True,
                "lora_rank": 16,
                "lora_alpha": 32,
                "load_in_4bit": hardware != "private_compute",
                **artifact_defaults,
            },
            watch=["train_loss", "eval_loss", "grad_norm", "truncation", "heldout_pass@k"],
            next_steps=[
                "Inspect generated examples for truncation.",
                "Run heldout trace eval and executable environment pass@k before routing.",
            ],
            docs=["strategy", "metrics", "autoresearch-campaign"],
        ),
        "dpo": TrainingRecipe(
            strategy="dpo",
            when_to_use="Preference refinement after SFT with chosen/rejected pairs for the same prompt.",
            starting_settings={
                "dpo_beta": 0.1,
                "learning_rate": 1e-5,
                "num_epochs": 1,
                "max_seq_length": 4096 if hardware != "local_12gb" else 2048,
                "use_lora": True,
                "load_in_4bit": hardware != "private_compute",
                **artifact_defaults,
            },
            watch=[
                "rewards/chosen",
                "rewards/rejected",
                "reward_margin",
                "preference_accuracy",
                "heldout_behavior",
            ],
            next_steps=[
                "Audit pairs for shared prompt identity.",
                "Compare against the SFT checkpoint on heldout eval.",
            ],
            docs=["strategy", "metrics", "glossary"],
        ),
        "grpo": TrainingRecipe(
            strategy="grpo",
            when_to_use="Verifier-backed RL when sampled attempts sometimes pass and sometimes fail.",
            starting_settings={
                "training_profile": "terminal_rl_tmax_like",
                "grpo_group_size": 32 if hardware in {"private_compute", "cloud"} else 8,
                "grpo_loss_type": "dapo",
                "filter_zero_std_groups": True,
                "active_sampling": True,
                "token_level_loss": True,
                "lm_head_fp32": True,
                "prompts_per_rollout_batch": 8,
                "max_tool_calls_per_episode": 64,
                **artifact_defaults,
            },
            watch=[
                "reward",
                "reward_std",
                "frac_reward_zero_std",
                "pass@1",
                "pass@k",
                "timeout_rate",
                "tamper_rate",
            ],
            next_steps=[
                "Confirm reward groups have non-zero variance.",
                "Export DPPO replay with behavior logprobs if using the DPPO path.",
            ],
            docs=["strategy", "metrics", "world-models", "terminal-rl-recipe"],
        ),
        "world-model": TrainingRecipe(
            strategy="world-model",
            when_to_use="Auxiliary terminal-dynamics learning around GRPO/DPPO replay.",
            starting_settings={
                "echo_enabled": True,
                "echo_aux_lambda": 0.05,
                "rwml_enabled": True,
                "rwml_distance_threshold": 0.2,
                "rwml_easy_pass_rate_threshold": 0.8,
                "rwml_easy_keep_probability": 0.1,
                "rwml_history_window": 4,
                "rwml_kl_beta": 0.0,
            },
            watch=[
                "world_model_records",
                "rwml_transitions",
                "echo_observation_chars",
                "echo_loss",
                "rwml_pass_rate",
                "heldout_pass@k",
            ],
            next_steps=[
                "Export replay with include_world_model_replay=true.",
                "Use bashgym replay summarize --json to inspect coverage.",
                "Run a tiny installed-backend smoke before real training.",
            ],
            docs=["world-models", "metrics", "glossary"],
        ),
        "reward-model": TrainingRecipe(
            strategy="reward-model",
            when_to_use=(
                "Preference RM, ORM, or PRM training before rejection sampling, "
                "trajectory scoring, reward audits, or RL with a learned reward."
            ),
            starting_settings={
                "reward_artifact": "reward_examples.jsonl",
                "reward_type": (
                    "preference_reward or outcome_reward; use process_reward only with step labels"
                ),
                "reward_loss": "pairwise_or_regression",
                "reward_scale": "declared_in_artifact",
                "learning_rate": 1e-5,
                "epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
                "max_seq_length": 4096 if hardware != "local_12gb" else 2048,
                "use_lora": True,
                "load_in_4bit": hardware != "private_compute",
                "eval_split_required": True,
            },
            watch=[
                "heldout_pair_accuracy",
                "calibration_error",
                "reward_margin",
                "length_bias",
                "task_family_breakdown",
                "reward_variance",
                "eval_only_leakage",
            ],
            next_steps=[
                "Validate reward examples before training: bashgym training reward-examples validate reward_examples.jsonl --strict --json.",
                "Keep RewardBench/CUARewardBench-style sources eval-only unless a source card explicitly allows training.",
                "Use the reward model first for audits, best-of-N, or rejection sampling with matched controls.",
            ],
            docs=["strategy", "metrics", "glossary"],
        ),
        "distillation": TrainingRecipe(
            strategy="distillation",
            when_to_use=(
                "Transfer behavior from a stronger teacher into a smaller student when "
                "teacher outputs or logits are available and deployability matters."
            ),
            starting_settings={
                "teacher_model": "<teacher-model-id>",
                "teacher_temperature": 0.7,
                "distillation_alpha": 0.5,
                "learning_rate": 2e-5,
                "num_epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
                "max_seq_length": 4096 if hardware != "local_12gb" else 2048,
                "use_lora": True,
                "load_in_4bit": hardware != "private_compute",
                **artifact_defaults,
            },
            watch=[
                "train_loss",
                "eval_loss",
                "teacher_student_kl",
                "heldout_pass@k",
                "tool_call_validity",
            ],
            next_steps=[
                "Verify teacher outputs and dataset provenance before training.",
                "Compare the student against both its base checkpoint and the teacher on heldout behavior.",
            ],
            docs=["strategy", "metrics", "glossary"],
        ),
        "session-distillation": TrainingRecipe(
            strategy="session-distillation",
            when_to_use=(
                "Failed trace spans contain local mistakes, retries, or recovery pivots "
                "that should be repaired without rewriting the full trajectory."
            ),
            starting_settings={
                "artifact": "session_distillation_records.jsonl",
                "session_distillation_alpha": 0.7,
                "session_distillation_temperature": 1.0,
                "session_distillation_min_confidence": 0.6,
                "session_distillation_mask_policy": "target_span_only",
                "session_distillation_context_mode": "hint_injected",
                "session_distillation_reader": "heuristic",
                "max_seq_length": 4096 if hardware != "local_12gb" else 2048,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
                "use_lora": True,
                "load_in_4bit": hardware != "private_compute",
                **artifact_defaults,
            },
            watch=[
                "session_distillation_loss",
                "session_distillation_kl",
                "session_distillation_ce",
                "session_distillation_masked_tokens",
                "reader_confidence",
                "heldout_recovery_accuracy",
                "tool_call_validity",
            ],
            next_steps=[
                "Build and validate session_distillation_records.jsonl from failed or recovery-rich traces.",
                "Inspect reader hints before training; noisy hints should be filtered or regenerated.",
                "Compare heldout recovery decisions against SFT and teacher-distillation baselines.",
            ],
            docs=[
                "session-distillation",
                "strategy",
                "metrics",
                "glossary",
            ],
        ),
    }
    if strategy in {"rlvr", "dppo"}:
        strategy = "grpo"
    if strategy not in base:
        raise SystemExit(f"unsupported strategy {strategy!r}; choose {', '.join(sorted(base))}")
    return base[strategy]


def _readiness_ladder(recipe: TrainingRecipe) -> list[dict[str, str]]:
    if recipe.strategy == "sft":
        return [
            {
                "stage": "data_contract",
                "evidence": "Gold examples are verified, deduplicated, and fit the selected max sequence length.",
                "promote_when": "Dataset inspection shows low truncation and no failed sessions mislabeled as gold.",
            },
            {
                "stage": "training_smoke",
                "evidence": "A short SFT run writes metrics with stable loss and no loader/template errors.",
                "promote_when": "Train loss moves down without grad norm spikes or obvious overfit.",
            },
            {
                "stage": "behavior_gate",
                "evidence": "Heldout trace eval and executable environment pass@k are attached.",
                "promote_when": "Behavior is not worse than baseline and pass@k improves or meets the route threshold.",
            },
        ]
    if recipe.strategy == "dpo":
        return [
            {
                "stage": "pair_contract",
                "evidence": "Chosen/rejected examples share the same prompt and differ by meaningful decisions.",
                "promote_when": "Pair audit finds no unrelated prompts, duplicated winners, or trivial rejected answers.",
            },
            {
                "stage": "preference_smoke",
                "evidence": "Reward margin and preference accuracy improve in a short run.",
                "promote_when": "Margin grows without chosen/rejected logprob collapse.",
            },
            {
                "stage": "behavior_gate",
                "evidence": "Heldout trace and environment gates compare against the SFT checkpoint.",
                "promote_when": "Preference improvements do not regress task behavior.",
            },
        ]
    if recipe.strategy == "distillation":
        return [
            {
                "stage": "teacher_data_contract",
                "evidence": "Teacher identity, outputs, dataset provenance, and student tokenization are pinned.",
                "promote_when": "Teacher examples are valid, contamination-reviewed, and reproducible.",
            },
            {
                "stage": "distillation_smoke",
                "evidence": "A short run records student loss and teacher/student divergence without loader errors.",
                "promote_when": "Loss is stable and the student preserves required output/tool format.",
            },
            {
                "stage": "behavior_gate",
                "evidence": "Heldout behavior compares the candidate with both the base student and teacher.",
                "promote_when": "The candidate improves over base without unacceptable teacher-gap or safety regression.",
            },
        ]
    if recipe.strategy == "reward-model":
        return [
            {
                "stage": "reward_artifact_contract",
                "evidence": "reward_examples.jsonl validates in strict mode with provenance, split, scale, and label metadata.",
                "promote_when": "No eval-only leakage, missing label source, missing split, or weak reward schema remains.",
            },
            {
                "stage": "heldout_reward_eval",
                "evidence": "Heldout pair accuracy, calibration, reward margin, and length-bias reports are saved.",
                "promote_when": "Heldout accuracy and calibration improve without selecting longer or easier artifacts only.",
            },
            {
                "stage": "use_site_gate",
                "evidence": "Reward-model use is tested through audit, best-of-N, or rejection sampling with a matched random control.",
                "promote_when": "Selected traces beat random-control traces on heldout pass@k and safety checks.",
            },
        ]
    if recipe.strategy == "world-model":
        return [
            {
                "stage": "replay_coverage",
                "evidence": "Replay summary reports world_model_records, ECHO observations, and RWML transitions.",
                "promote_when": "Coverage is non-zero for every enabled ECHO/RWML objective.",
            },
            {
                "stage": "backend_probe",
                "evidence": "Smoke bundle builds ECHO masks, RWML targets, and DPPO launch env vars.",
                "promote_when": "contract_ready=true and the probe reports observation tokens plus transition targets.",
            },
            {
                "stage": "diagnostic_quality",
                "evidence": "Backend metrics include echo_loss, rwml_pass_rate, and embedding-distance stats.",
                "promote_when": "Quality improves on heldout transitions and correlates with pass@k or fewer failures.",
            },
        ]
    if recipe.strategy == "session-distillation":
        return [
            {
                "stage": "record_contract",
                "evidence": "session_distillation_records.jsonl validates with original/hinted contexts, target text, target_span_only mask, verifier outcome, and provenance.",
                "promote_when": "Reader hints are inspectable, confidence-filtered, and tied to real failed/recovery spans.",
            },
            {
                "stage": "masked_loss_smoke",
                "evidence": "A short run writes session_distillation_loss, KL, CE, and masked-token metrics.",
                "promote_when": "Masked loss moves without zero masked tokens, loader errors, or hint leakage into original contexts.",
            },
            {
                "stage": "behavior_gate",
                "evidence": "Heldout recovery-decision checks and executable task behavior compare against SFT or teacher-distillation baselines.",
                "promote_when": "Recovery decisions improve without tool-format, timeout, verifier, or pass@k regression.",
            },
        ]
    return [
        {
            "stage": "rollout_contrast",
            "evidence": "Served/model rollouts produce pass/fail variation for the same prompt groups.",
            "promote_when": "reward_std is non-zero and frac_reward_zero_std is not dominating sampled groups.",
        },
        {
            "stage": "replay_contract",
            "evidence": "DPPO replay summary shows behavior logprobs and train logprobs where optimizer updates need them.",
            "promote_when": "behavior_logprobs_ready_records and train_logprobs_ready_records cover the replay.",
        },
        {
            "stage": "backend_smoke",
            "evidence": "training smoke-bundle writes readiness artifacts and a one-step backend run starts on a private compute target/backend.",
            "promote_when": "contract_ready=true, optimizer_ready=true for DPPO, and backend logs metrics/output.",
        },
        {
            "stage": "release_gate",
            "evidence": "Heldout, pass@k, tamper, spurious-reward, and external evidence are attached.",
            "promote_when": "Candidate beats or matches baseline without verifier, timeout, safety, or tamper regressions.",
        },
    ]


def _adjustment_rules(recipe: TrainingRecipe) -> list[dict[str, str]]:
    rules = [
        {
            "signal": "loss improves but heldout pass@k is flat",
            "action": "Inspect truncation and data quality; add verifier-backed examples before increasing epochs.",
        },
        {
            "signal": "timeouts, verifier errors, or tamper attempts rise",
            "action": "Stop promotion work, inspect rollouts, fix the environment or reward before training longer.",
        },
    ]
    if recipe.strategy == "sft":
        return rules + [
            {
                "signal": "eval loss rises while train loss falls",
                "action": "Lower epochs or learning rate, add dropout, and re-balance weak examples out of gold.",
            },
            {
                "signal": "tool-call format remains unreliable",
                "action": "Add clean format-heavy gold traces before moving to DPO or RL.",
            },
        ]
    if recipe.strategy == "dpo":
        return rules + [
            {
                "signal": "reward margin grows but behavior worsens",
                "action": "Lower beta or LR and rebuild pairs from same-prompt decision mistakes.",
            },
            {
                "signal": "preference accuracy is noisy",
                "action": "Audit prompt identity and remove trivial or unrelated rejected examples.",
            },
        ]
    if recipe.strategy == "distillation":
        return rules + [
            {
                "signal": "student loss improves but the teacher gap or heldout behavior does not",
                "action": "Audit teacher targets, lower distillation alpha, or add clean task labels before training longer.",
            },
            {
                "signal": "tool format or safety regresses toward noisy teacher behavior",
                "action": "Stop promotion, filter teacher outputs, and mix verified SFT examples into the next run.",
            },
        ]
    if recipe.strategy == "reward-model":
        return rules + [
            {
                "signal": "heldout pair accuracy is high but calibration is poor",
                "action": "Keep the reward model audit-only, calibrate scores, and avoid best-of-N selection.",
            },
            {
                "signal": "length bias or task-family skew appears",
                "action": "Add length/task-family slices and block use on weak domains until labels improve.",
            },
            {
                "signal": "reward variance is near zero",
                "action": "Rebuild labels or use verifier rewards before using the model for RL or rejection sampling.",
            },
        ]
    if recipe.strategy == "world-model":
        return rules + [
            {
                "signal": "world-model coverage exists but quality is unclear",
                "action": "Run a tiny backend smoke that logs ECHO/RWML quality; keep metrics diagnostic-only.",
            },
            {
                "signal": "RWML pass rate is high but pass@k does not move",
                "action": "Tighten the distance threshold or mine high-error transitions for curriculum data.",
            },
        ]
    if recipe.strategy == "session-distillation":
        return rules + [
            {
                "signal": "masked tokens are zero or missing",
                "action": "Rebuild records so target_text and target_span point to the exact command/tool tokens being trained.",
            },
            {
                "signal": "reader confidence is low or hints are noisy",
                "action": "Raise min confidence, inspect failed spans, or switch to a model-reader audit before training.",
            },
            {
                "signal": "masked loss improves but heldout recovery decisions are flat",
                "action": "Use clearer failure/recovery spans or move broader mistakes to DPO/GRPO instead of increasing alpha.",
            },
        ]
    return rules + [
        {
            "signal": "reward_std is zero or frac_reward_zero_std is near 1.0",
            "action": "Enable active sampling, increase group size if compute allows, or return to SFT/distillation.",
        },
        {
            "signal": "smoke bundle has contract_ready=false",
            "action": "Fix replay/logprob/world-model coverage locally before spending private compute time.",
        },
    ]


def _metric_catalog() -> list[dict[str, Any]]:
    return [
        {
            "id": "setup_contracts",
            "role": "setup_check",
            "metrics": [
                "dataset_size",
                "truncation",
                "contract_ready",
                "optimizer_ready",
                "world_model_records",
            ],
            "decision": "Fix before training or before spending private compute/backend time.",
        },
        {
            "id": "optimization_health",
            "role": "training_health",
            "metrics": ["train_loss", "eval_loss", "grad_norm", "learning_rate", "kl", "entropy"],
            "decision": "Tune LR, warmup, epochs, sequence length, and loss weights.",
        },
        {
            "id": "session_distillation_health",
            "role": "training_health",
            "metrics": [
                "session_distillation_loss",
                "session_distillation_kl",
                "session_distillation_ce",
                "session_distillation_masked_tokens",
                "reader_confidence",
            ],
            "decision": "Trust only when masked loss aligns with heldout recovery decisions and tool validity.",
        },
        {
            "id": "preference_health",
            "role": "preference_health",
            "metrics": [
                "rewards/chosen",
                "rewards/rejected",
                "reward_margin",
                "preference_accuracy",
            ],
            "decision": "Trust only when heldout behavior does not regress against the SFT base.",
        },
        {
            "id": "reward_model_health",
            "role": "reward_model_health",
            "metrics": [
                "heldout_pair_accuracy",
                "calibration_error",
                "reward_margin",
                "length_bias",
                "task_family_breakdown",
                "reward_variance",
            ],
            "decision": "Use learned rewards only after heldout reward quality and bias checks pass.",
        },
        {
            "id": "rl_signal_quality",
            "role": "rl_signal_quality",
            "metrics": [
                "reward",
                "reward_std",
                "frac_reward_zero_std",
                "verifier_error_rate",
                "timeout_rate",
            ],
            "decision": "Scale RL only when reward groups have contrast and verifier errors are low.",
        },
        {
            "id": "behavior_evidence",
            "role": "behavior_evidence",
            "metrics": [
                "pass@1",
                "pass@k",
                "heldout_trace_delta",
                "holdout_comparison_delta",
                "external_benchmark_score",
            ],
            "decision": "Use these to decide whether the model is actually better.",
        },
        {
            "id": "safety_release",
            "role": "safety_release",
            "metrics": [
                "tamper_rate",
                "spurious_control_pass@1",
                "canary_failures",
                "verifier_error_rate",
            ],
            "decision": "Any tamper or reward-hacking signal blocks promotion.",
        },
        {
            "id": "world_model_diagnostics",
            "role": "world_model_diagnostic",
            "metrics": [
                "echo_loss",
                "echo_loss_delta",
                "rwml_pass_rate",
                "embedding_distance_mean",
                "embedding_distance_p95",
                "exit_code_accuracy",
                "test_result_accuracy",
            ],
            "decision": "Use for curriculum and diagnosis until correlated with pass@k and safety.",
        },
        {
            "id": "hardware_efficiency",
            "role": "operational_health",
            "metrics": [
                "tokens_per_second",
                "gpu_memory_peak_gb",
                "oom_count",
                "backend_import_status",
            ],
            "decision": "Use to size batch, sequence length, backend choice, and compute-target readiness.",
        },
    ]


def _recipe_stages() -> list[dict[str, str]]:
    return [
        {
            "id": "orient",
            "operator_question": "What are we trying to teach: format, preference, verifier outcome, or dynamics?",
            "proceed_when": "A strategy and first evaluation gate are selected before training.",
        },
        {
            "id": "data_contract",
            "operator_question": "Is the data valid for the selected strategy?",
            "proceed_when": "Examples, pairs, environments, or replay pass schema and split checks.",
        },
        {
            "id": "local_smoke",
            "operator_question": "Can a tiny run write metrics and artifacts locally?",
            "proceed_when": "Metrics JSONL, logs, and expected artifacts exist without loader/template errors.",
        },
        {
            "id": "behavior_baseline",
            "operator_question": "What does the base/SFT model solve before new RL or DPPO work?",
            "proceed_when": "Heldout trace or environment pass@k baseline is saved.",
        },
        {
            "id": "training_run",
            "operator_question": "Did the run improve the intended signal without breaking operations?",
            "proceed_when": "Training health, signal quality, timeout, verifier, and OOM metrics are acceptable.",
        },
        {
            "id": "release_evidence",
            "operator_question": "Did behavior improve on heldout tasks and controls?",
            "proceed_when": "Heldout, pass@k, holdout comparison, spurious, tamper, and benchmark evidence are attached.",
        },
        {
            "id": "backend_smoke",
            "operator_question": "If using DPPO/ECHO/RWML, can the installed backend consume the handoff?",
            "proceed_when": "Smoke bundle is ready and one installed-backend smoke saves logs/artifacts.",
        },
        {
            "id": "route_or_iterate",
            "operator_question": "Where is the student proven good enough, and where should it fall back?",
            "proceed_when": "Routing scope, rollback path, and next-data plan are explicit.",
        },
    ]


def _education_path() -> list[dict[str, str]]:
    return [
        {
            "id": "mental_model",
            "read": "docs/training/strategy-guide.md",
            "goal": "Understand traces, environments, strategies, and why loss is not release evidence.",
        },
        {
            "id": "settings",
            "read": "bashgym training plan --strategy sft --json",
            "goal": "Read starting settings plus per-setting guidance before changing inputs.",
        },
        {
            "id": "metrics",
            "read": "docs/training/metrics-runbook.md",
            "goal": "Know which metrics are setup checks, health signals, behavior evidence, or blockers.",
        },
        {
            "id": "terminal_rl_recipe",
            "read": "docs/training/tmax-terminal-rl-recipe.md",
            "goal": "Follow the environment-to-replay-to-backend sequence without skipping eval gates.",
        },
        {
            "id": "session_distillation",
            "read": "docs/training/session-distillation.md",
            "goal": "Understand one-rollout hint insertion, target-span masking, and when to use the method.",
        },
        {
            "id": "world_models",
            "read": "docs/training/world-models.md",
            "goal": "Use ECHO/RWML as diagnostics until correlated with heldout pass@k and safety.",
        },
        {
            "id": "private_compute_finalization",
            "read": "docs/training/autoresearch-campaign.md",
            "goal": "Connect training and evaluation stages to the baseline-first experiment loop.",
        },
    ]


def _capability_matrix() -> dict[str, Any]:
    return {
        "status_key": {
            "ready": "User-facing workflow has implementation plus docs/tests or smoke evidence.",
            "ready_with_evidence": "Usable when the user supplies the required data, verifier, or release evidence.",
            "backend_dependent": "BashGym has contracts/adapters/planning, but an installed trainer backend must prove execution.",
            "diagnostic": "Useful for investigation or curriculum; not enough to approve promotion by itself.",
        },
        "journey": [
            {
                "stage": "learn_and_plan",
                "can_do": "Inspect training docs, generate starter plans, and choose a strategy.",
                "surfaces": ["Training Guides UI", "bashgym manifest", "bashgym training plan"],
                "evidence": ["plan JSON", "chosen strategy rationale"],
            },
            {
                "stage": "build_data",
                "can_do": "Convert traces, custom JSONL, decision pairs, failed-span Session Distillation records, security data, and terminal environments into artifacts.",
                "surfaces": ["Trace import", "Data Designer", "Decision DPO", "Environment Lab"],
                "evidence": [
                    "dataset manifests",
                    "quality labels",
                    "contamination checks",
                    "verifier metadata",
                ],
            },
            {
                "stage": "train",
                "can_do": "Run or plan SFT, DPO, GRPO/RLVR, distillation, Session Distillation, cascade RL, DPPO, and ECHO/RWML objectives.",
                "surfaces": [
                    "Training Config",
                    "Training Dashboard",
                    "trainer API",
                    "generated scripts",
                ],
                "evidence": [
                    "config snapshot",
                    "logs",
                    "metrics JSONL",
                    "checkpoints",
                    "backend version",
                ],
            },
            {
                "stage": "evaluate",
                "can_do": "Run heldout traces, environment pass@k, holdout gates, comparisons, canaries, and benchmark ingest.",
                "surfaces": ["Evaluator", "Environment Lab", "/api/eval/*", "model registry"],
                "evidence": [
                    "release verdict JSON",
                    "pass@k reports",
                    "holdout manifests",
                    "benchmark manifests",
                ],
            },
            {
                "stage": "analyze_and_promote",
                "can_do": "Combine metrics, replay, smoke readiness, and release evidence before routing.",
                "surfaces": [
                    "bashgym training analyze",
                    "Training Monitor",
                    "model registry",
                    "router",
                ],
                "evidence": ["analysis JSON", "release gate", "rollback path"],
            },
        ],
        "platform_surfaces": [
            {
                "id": "agent_cli",
                "role": "Machine-readable inspection, planning, replay summaries, smoke bundles, and conservative run analysis.",
                "commands": [
                    "bashgym manifest --json",
                    "bashgym training capabilities --json",
                    "bashgym training docs --topic <topic> --json",
                    "bashgym training plan --strategy <strategy> --json",
                    "bashgym replay summarize <path> --json",
                    "bashgym training smoke-bundle --replay <path> --output-dir <dir> --json",
                    "bashgym training analyze --metrics <path> --replay <path> --smoke-bundle <path> --release-evidence <path> --json",
                    "bashgym serve --host 127.0.0.1 --port 8003",
                ],
                "best_for": [
                    "new-session handoff",
                    "agent automation",
                    "compute-target artifact preparation",
                    "post-run diagnosis",
                ],
            },
            {
                "id": "training_api",
                "role": "Start, monitor, pause/resume/stop, export, and inspect training runs through the existing FastAPI backend.",
                "endpoints": [
                    "POST /api/training/start",
                    "GET /api/training/{run_id}",
                    "POST /api/training/{run_id}/pause",
                    "POST /api/training/{run_id}/resume",
                    "POST /api/training/{run_id}/stop",
                    "GET /api/training/runs",
                    "GET /api/training/runs/{run_id}/metrics",
                    "POST /api/training/export",
                    "POST /api/training/managed/submit",
                ],
                "best_for": ["UI-backed training", "managed jobs", "metrics persistence"],
            },
            {
                "id": "environment_api",
                "role": "Import, normalize, decontaminate, materialize, roll out, and gate executable terminal environments.",
                "endpoints": [
                    "GET /api/environments/pipelines",
                    "POST /api/environments/normalize",
                    "POST /api/environments/import-jsonl",
                    "POST /api/environments/decontaminate",
                    "POST /api/environments/materialize",
                    "POST /api/eval/environments/passk",
                    "POST /api/eval/environments/local-rollout-passk",
                    "POST /api/eval/environments/model-rollout-passk",
                    "POST /api/eval/environments/holdout-gate",
                    "POST /api/eval/environments/holdout-comparison",
                    "POST /api/eval/environments/spurious-reward-control",
                    "POST /api/eval/environments/reward-hacking-canaries",
                ],
                "best_for": ["TMax-style tasks", "terminal RL", "release gates"],
            },
            {
                "id": "eval_api",
                "role": "Combine heldout trace, executable-environment, public benchmark, and registry evidence.",
                "endpoints": [
                    "POST /api/eval/heldout",
                    "GET /api/eval/heldout/{job_id}",
                    "GET /api/eval/verdict/{model_id}",
                    "GET /api/eval/benchmark-commands",
                    "POST /api/eval/benchmarks/ingest",
                    "POST /api/eval/benchmarks/external-ingest",
                    "POST /api/eval/environments/dppo-replay/enrich",
                    "POST /api/eval/environments/dppo-replay/smoke-plan",
                ],
                "best_for": ["release evidence", "public benchmark ingest", "DPPO handoff"],
            },
            {
                "id": "device_and_hardware_api",
                "role": "Discover, register, preflight, and select private compute targets before large runs.",
                "endpoints": [
                    "GET /api/devices",
                    "POST /api/devices",
                    "POST /api/devices/discover",
                    "POST /api/devices/{device_id}/set-default",
                    "POST /api/devices/{device_id}/preflight",
                    "GET /api/ssh/preflight",
                    "GET /api/system/info",
                    "GET /api/system/gpus",
                    "GET /api/system/recommendations",
                    "GET /api/models/discover",
                ],
                "best_for": [
                    "compute-target readiness",
                    "private compute training",
                    "model fit checks",
                ],
            },
            {
                "id": "ui_surfaces",
                "role": "Human-facing control rooms for configuring, teaching, evaluating, and comparing training work.",
                "screens": [
                    "Training Monitor",
                    "Training Configuration",
                    "Training Guides",
                    "World-Model Quality panel",
                    "Factory -> Environment Lab",
                    "Evaluator -> Held-out Gate",
                    "Evaluator -> External benchmark ingest",
                    "Models -> profile, leaderboard, comparison, trends",
                    "Settings/Devices for private compute targets and model providers",
                ],
                "best_for": [
                    "operator education",
                    "guided config",
                    "manual evidence attachment",
                    "model promotion review",
                ],
            },
        ],
        "metric_catalog": _metric_catalog(),
        "recipe_stages": _recipe_stages(),
        "education_path": _education_path(),
        "data_sources": [
            {
                "id": "gold_traces",
                "status": "ready",
                "produces": [
                    "structured tool-call messages",
                    "SFT examples",
                    "DPO chosen examples",
                ],
                "best_for": ["first SFT baseline", "format learning", "repo-specific specialists"],
                "quality_gate": "Gold traces should be verified, complete, deduplicated, and low-truncation.",
            },
            {
                "id": "silver_bronze_failed_traces",
                "status": "ready_with_evidence",
                "produces": ["DPO rejected examples", "failure analysis", "curriculum gaps"],
                "best_for": ["preference training", "decision-level contrast", "metrics debugging"],
                "quality_gate": "Do not mix failed traces into SFT as success examples.",
            },
            {
                "id": "custom_jsonl",
                "status": "ready",
                "produces": ["SFT/DPO-compatible message datasets"],
                "best_for": [
                    "curated external data",
                    "hand-authored examples",
                    "migration from other tools",
                ],
                "quality_gate": "Validate message schema, tool-call JSON strings, and source manifests.",
            },
            {
                "id": "security_datasets",
                "status": "ready_with_evidence",
                "produces": ["security-specialist examples", "classification/analysis traces"],
                "best_for": ["malware/phishing/security-specialist behavior"],
                "quality_gate": "Preserve source labels, enrichment mode, and domain-specific safety context.",
            },
            {
                "id": "synthetic_data_designer",
                "status": "ready_with_evidence",
                "produces": [
                    "synthetic SFT rows",
                    "DPO pairs",
                    "tool-use rows",
                    "terminal environment proposals",
                ],
                "best_for": ["coverage expansion", "schema evolution", "environment generation"],
                "quality_gate": "Keep seed/source manifest, validator status, and decontamination metadata.",
            },
            {
                "id": "session_distillation_records",
                "status": "ready_with_evidence",
                "produces": ["hint-injected contexts", "target spans", "masked loss records"],
                "best_for": ["local failed-action repair", "recovery pivots", "retry-loop cleanup"],
                "quality_gate": "Original context must stay hint-free, hinted context must contain the hint tag, and target_span_only masks must align to target_text.",
            },
            {
                "id": "terminal_environments",
                "status": "ready_with_evidence",
                "produces": [
                    "rollout attempts",
                    "verifier rewards",
                    "pass@k reports",
                    "DPPO replay",
                ],
                "best_for": ["GRPO/RLVR", "DPPO", "holdout gates", "world-model replay"],
                "quality_gate": "Materialization, verifier-only pass, protected-file manifest, and split metadata must exist.",
            },
            {
                "id": "public_preference_reward_sources",
                "status": "ready_with_evidence",
                "produces": [
                    "DPO pairs",
                    "reward examples",
                    "reward-model eval manifests",
                ],
                "best_for": ["DPO", "Preference RM", "ORM", "PRM", "reward audits"],
                "quality_gate": "Preserve source manifest, label source, split, reward scale, and eval-only policy.",
            },
        ],
        "artifact_contracts": [
            {
                "id": "training_examples_jsonl",
                "owner_stage": "build_data",
                "used_by": ["SFT", "DPO", "distillation", "external trainers"],
                "must_preserve": ["messages", "tools", "metadata", "source_trace", "quality_score"],
            },
            {
                "id": "dpo_pairs_jsonl",
                "owner_stage": "build_data",
                "used_by": ["DPO", "preference ecosystem export"],
                "must_preserve": [
                    "prompt identity",
                    "chosen",
                    "rejected",
                    "pair source",
                    "quality labels",
                ],
            },
            {
                "id": "reward_examples_jsonl",
                "owner_stage": "build_data",
                "used_by": ["Preference RM", "ORM", "PRM", "rejection sampling"],
                "must_preserve": [
                    "reward type",
                    "prompt or trajectory",
                    "reward value or step rewards",
                    "label source",
                    "reward scale",
                    "split/decontamination metadata",
                ],
            },
            {
                "id": "reward_eval_json",
                "owner_stage": "evaluate_reward_model",
                "used_by": ["Preference RM", "ORM", "PRM", "RunCard promotion evidence"],
                "must_preserve": [
                    "heldout pair accuracy",
                    "calibration error",
                    "reward margin",
                    "length bias",
                    "task-family breakdown",
                    "eval-only leakage checks",
                ],
            },
            {
                "id": "session_distillation_records_jsonl",
                "owner_stage": "build_data",
                "used_by": [
                    "Session Distillation",
                    "Data Designer reader audit",
                    "RunCard promotion evidence",
                ],
                "must_preserve": [
                    "original_context",
                    "hinted_context",
                    "hint_text",
                    "target_text",
                    "target_span",
                    "loss_mask",
                    "reader_confidence",
                    "verifier_outcome",
                    "source_metadata",
                ],
            },
            {
                "id": "environment_spec",
                "owner_stage": "build_data",
                "used_by": ["environment rollouts", "pass@k", "holdout gates", "terminal RL"],
                "must_preserve": [
                    "id",
                    "instruction",
                    "workspace/build hints",
                    "verifier",
                    "protected-file manifest",
                ],
            },
            {
                "id": "metrics_jsonl",
                "owner_stage": "train",
                "used_by": ["training analyze", "Training Monitor", "release review"],
                "must_preserve": [
                    "step",
                    "loss/reward",
                    "reward_std",
                    "pass@k",
                    "timeout/tamper",
                    "world-model metrics",
                ],
            },
            {
                "id": "dppo_replay_jsonl",
                "owner_stage": "train",
                "used_by": ["DPPO backend", "ECHO/RWML backend probes", "training smoke-bundle"],
                "must_preserve": [
                    "environment",
                    "trajectory",
                    "reward",
                    "behavior/train logprobs",
                    "world_model payload",
                ],
            },
            {
                "id": "backend_smoke_bundle",
                "owner_stage": "prepare_backend_smoke",
                "used_by": [
                    "compute-target preflight",
                    "installed-backend smoke",
                    "training analyze",
                ],
                "must_preserve": [
                    "backend_smoke_readiness.json",
                    "dppo_replay_summary.json",
                    "world_model_backend_probe.json",
                    "dppo_launch_env.json",
                ],
            },
            {
                "id": "release_evidence_json",
                "owner_stage": "evaluate",
                "used_by": ["release gate", "model registry", "router decision"],
                "must_preserve": [
                    "heldout verdict",
                    "environment gates",
                    "external benchmark evidence",
                    "diagnostic world_model_quality",
                ],
            },
        ],
        "model_family_support": [
            {
                "id": "gemma4",
                "status": "profiled",
                "tool_call_format": "gemma4_delimited",
                "training_notes": [
                    "thinking template",
                    "multimodal module excludes",
                    "Gemma-specific patch",
                ],
                "best_fit": [
                    "small local specialists",
                    "larger GPU runs",
                    "MoE targets when hardware allows",
                ],
            },
            {
                "id": "qwen3",
                "display_name": "Qwen3 / Qwen3.6 family",
                "status": "profiled",
                "tool_call_format": "qwen_xml",
                "training_notes": ["thinking template", "long-context coding/reasoning family"],
                "checkpoint_guidance": "Prefer the newest compatible Qwen3.6, Qwen3-Coder, or provider-hosted Qwen3 checkpoint for the target hardware/backend.",
                "best_fit": ["coding agents", "terminal RL", "long-context traces"],
            },
            {
                "id": "llama3",
                "status": "profiled",
                "tool_call_format": "openai_json",
                "training_notes": ["OpenAI-style tool-call JSON"],
                "best_fit": ["general instruct baselines", "portable adapter experiments"],
            },
            {
                "id": "generic_hf_causal_lm",
                "status": "fallback",
                "tool_call_format": "openai_json",
                "training_notes": [
                    "works when no family-specific profile matches",
                    "add a profile for production-quality support",
                ],
                "best_fit": ["new open-weight models", "quick compatibility tests"],
            },
        ],
        "hardware_profiles": [
            {
                "id": "local_12gb",
                "best_for": ["fast iteration", "smoke tests", "small LoRA/QLoRA specialists"],
                "recommended_settings": [
                    "batch_size=1",
                    "gradient_accumulation_steps=8",
                    "max_seq_length=2048",
                    "load_in_4bit=true",
                ],
                "watch": ["OOM", "truncation", "large-vocab loss memory"],
            },
            {
                "id": "local_24gb",
                "best_for": ["larger local adapters", "longer traces", "stronger SFT baselines"],
                "recommended_settings": [
                    "max_seq_length=4096",
                    "LoRA rank 16-32",
                    "QLoRA for dense models",
                ],
                "watch": ["eval loss", "adapter overfit", "checkpoint size"],
            },
            {
                "id": "private_compute_target",
                "best_for": [
                    "larger dense/MoE targets",
                    "full or longer-context fine-tunes",
                    "DPPO/ECHO/RWML backend smoke",
                ],
                "recommended_settings": [
                    "Python 3.12 CUDA env",
                    "plain Transformers fallback when Unsloth cannot load",
                    "one-step backend smoke before scaling",
                ],
                "watch": ["backend imports", "CUDA/Triton compatibility", "artifact sync"],
            },
            {
                "id": "cloud_backend",
                "best_for": [
                    "managed fine-tunes",
                    "large batch experiments",
                    "external trainer backends",
                ],
                "recommended_settings": [
                    "preserve BashGym manifests",
                    "ingest metrics/release evidence back locally",
                ],
                "watch": ["data egress", "benchmark leakage", "reproducibility"],
            },
        ],
        "config_axes": [
            {
                "id": "data_scope",
                "choices": ["generalist", "mixed", "specialist"],
                "decision_rule": "Start generalist; use specialist only when a repo/domain has enough verified traces.",
            },
            {
                "id": "adapter_mode",
                "choices": ["LoRA", "QLoRA", "full fine-tune"],
                "decision_rule": "Use QLoRA on constrained local GPUs; consider full fine-tune only with abundant remote memory.",
            },
            {
                "id": "sequence_length",
                "choices": ["2048", "4096", "8192+"],
                "decision_rule": "Use the shortest context that preserves verifier output, final edit, and recovery steps.",
            },
            {
                "id": "terminal_rl_sampling",
                "choices": [
                    "group size",
                    "prompts per rollout batch",
                    "max tool calls",
                    "active sampling",
                    "zero-std filtering",
                ],
                "decision_rule": "Increase sample volume only when reward groups have contrast and verifier errors are low.",
            },
            {
                "id": "world_model_objectives",
                "choices": ["ECHO", "RWML", "both", "off"],
                "decision_rule": "Enable only when replay carries observations/transitions; keep quality metrics diagnostic.",
            },
            {
                "id": "promotion_thresholds",
                "choices": [
                    "heldout pass@k",
                    "holdout comparison delta",
                    "timeout/tamper limits",
                    "external benchmark minimums",
                ],
                "decision_rule": "Set thresholds before training and preserve the release evidence used to decide.",
            },
        ],
        "training": [
            {
                "id": "sft",
                "name": "Supervised fine-tuning",
                "status": "ready",
                "use_when": "The model needs tool-call format, repo conventions, or a first local baseline.",
                "knobs": ["learning_rate", "epochs", "max_seq_length", "lora_rank", "load_in_4bit"],
                "evidence": ["eval_loss", "heldout trace behavior", "environment pass@k"],
                "plan_command": "bashgym training plan --strategy sft --json",
            },
            {
                "id": "dpo",
                "name": "Direct preference optimization",
                "status": "ready",
                "use_when": "You have chosen/rejected responses for the same prompt, usually after SFT.",
                "knobs": ["dpo_beta", "learning_rate", "epochs", "pair filtering"],
                "evidence": ["reward margin", "preference accuracy", "no heldout regression"],
                "plan_command": "bashgym training plan --strategy dpo --json",
            },
            {
                "id": "reward_modeling",
                "name": "Reward-model, ORM, and PRM lane",
                "status": "ready_with_evidence",
                "use_when": "You need a learned scorer for reward audits, best-of-N, rejection sampling, or later RL.",
                "knobs": [
                    "reward_artifact",
                    "reward_type",
                    "reward_loss",
                    "reward_scale",
                    "learning_rate",
                ],
                "evidence": [
                    "strict reward examples",
                    "fixture smoke artifacts",
                    "heldout pair accuracy",
                    "calibration",
                    "length/task-family bias checks",
                ],
                "plan_command": "bashgym training plan --strategy reward-model --json",
            },
            {
                "id": "grpo_rlvr",
                "name": "GRPO/RLVR terminal RL",
                "status": "ready_with_evidence",
                "use_when": "Executable verifiers exist and sampled attempts sometimes pass and sometimes fail.",
                "knobs": [
                    "training_profile",
                    "grpo_group_size",
                    "active_sampling",
                    "filter_zero_std_groups",
                ],
                "evidence": ["reward_std", "frac_reward_zero_std", "pass@k", "timeout/tamper rate"],
                "plan_command": "bashgym training plan --strategy grpo --data terminal_envs --json",
            },
            {
                "id": "distillation",
                "name": "Teacher distillation",
                "status": "ready",
                "use_when": "A smaller model is too weak for RL or should imitate a stronger teacher.",
                "knobs": ["teacher_model", "teacher_temperature", "distillation_alpha"],
                "evidence": [
                    "student pass@k",
                    "teacher comparison",
                    "tool-format regression check",
                ],
                "plan_command": "bashgym training docs --topic strategy --json",
            },
            {
                "id": "session_distillation",
                "name": "Session Distillation",
                "status": "ready_with_evidence",
                "use_when": "Failed trace spans show local mistakes that can be repaired with a short hint without replacing the trajectory.",
                "knobs": [
                    "session_distillation_alpha",
                    "session_distillation_temperature",
                    "session_distillation_min_confidence",
                    "target_span_only mask",
                    "reader",
                ],
                "evidence": [
                    "valid session_distillation_records.jsonl",
                    "masked KL/CE metrics",
                    "heldout recovery-decision accuracy",
                    "tool-call validity",
                ],
                "plan_command": "bashgym training plan --strategy session-distillation --json",
            },
            {
                "id": "cascade_rl",
                "name": "Cascade RL",
                "status": "ready_with_evidence",
                "use_when": "You need staged domain learning and final generalist behavior.",
                "knobs": [
                    "domain stages",
                    "stage steps",
                    "private compute target",
                    "MOPD settings",
                ],
                "evidence": ["per-domain holdouts", "stage forgetting", "final generalist holdout"],
                "plan_command": "bashgym training docs --topic strategy --json",
            },
            {
                "id": "dppo_replay",
                "name": "DPPO replay/backend path",
                "status": "backend_dependent",
                "use_when": "You have terminal rollouts, behavior/train logprobs, and an external backend.",
                "knobs": [
                    "backend",
                    "Binary-TV/KL threshold",
                    "replay path",
                    "train-logprob enrichment",
                ],
                "evidence": [
                    "backend_smoke_readiness.json",
                    "mask telemetry",
                    "one-step backend logs",
                ],
                "plan_command": "bashgym training smoke-bundle --replay <path> --output-dir <dir> --json",
            },
            {
                "id": "echo_rwml",
                "name": "ECHO/RWML world-model objectives",
                "status": "backend_dependent",
                "use_when": "You want terminal-dynamics prediction for auxiliary loss, reward shaping, or curriculum.",
                "knobs": [
                    "echo_aux_lambda",
                    "rwml_distance_threshold",
                    "rwml_history_window",
                    "embedding model",
                ],
                "evidence": [
                    "ECHO loss",
                    "RWML pass rate",
                    "embedding distance",
                    "heldout correlation",
                ],
                "plan_command": "bashgym training plan --strategy world-model --json",
            },
        ],
        "evaluation": [
            {
                "id": "heldout_trace",
                "status": "ready",
                "proves": "Candidate behavior against baseline traces without train-set reuse.",
                "blocks_on": [
                    "negative trace delta",
                    "forgetting drops",
                    "weak bootstrap confidence",
                ],
            },
            {
                "id": "environment_passk",
                "status": "ready",
                "proves": "Whether the agent solves executable terminal tasks across attempts.",
                "blocks_on": ["broken verifier", "timeout surge", "tamper/invalid attempts"],
            },
            {
                "id": "environment_holdout_gate",
                "status": "ready",
                "proves": "Whether a candidate survives grouped unseen environments.",
                "blocks_on": [
                    "contamination",
                    "pass@1 below threshold",
                    "timeout/tamper above threshold",
                ],
            },
            {
                "id": "holdout_comparison",
                "status": "ready",
                "proves": "Whether candidate beats base on the same holdout environments.",
                "blocks_on": [
                    "delta too small",
                    "confidence interval includes zero",
                    "operational regressions",
                ],
            },
            {
                "id": "spurious_reward_and_tamper",
                "status": "ready",
                "proves": "Whether reward gains come from shortcuts, leakage, or protected-file edits.",
                "blocks_on": ["spurious reward success", "verifier/test/fixture tamper"],
            },
            {
                "id": "external_benchmark_ingest",
                "status": "ready_with_evidence",
                "proves": "Public harness evidence from Terminal-Bench, BFCL, SWE-bench, lm-eval, or generic JSON.",
                "blocks_on": ["missing manifest", "harness failure", "benchmark/train leakage"],
            },
            {
                "id": "world_model_quality",
                "status": "diagnostic",
                "proves": "Whether ECHO/RWML quality metrics exist and improve.",
                "blocks_on": ["must not ship by itself", "needs pass@k and safety correlation"],
            },
        ],
        "backend_stacks": [
            {"id": "trl", "role": "Reference SFT/DPO/GRPO semantics and generated-script shape."},
            {"id": "unsloth", "role": "Fast local LoRA/QLoRA SFT, DPO, and GRPO when supported."},
            {"id": "plain_transformers_peft", "role": "Hardware/model compatibility fallback."},
            {"id": "verl", "role": "External scale-out RL backend candidate for DPPO/GRPO smoke."},
            {"id": "skyrl", "role": "External multi-turn/tool/environment RL backend candidate."},
            {"id": "openrlhf", "role": "External Ray/vLLM RLHF/RLVR backend candidate."},
            {
                "id": "axolotl_torchtune_llamafactory",
                "role": "Optional recipe/export or baseline ecosystems.",
            },
        ],
        "recommended_paths": [
            {
                "id": "first_student",
                "steps": [
                    "gold traces",
                    "SFT",
                    "heldout trace eval",
                    "environment pass@k",
                    "conservative routing",
                ],
            },
            {
                "id": "terminal_rl",
                "steps": [
                    "environment pool",
                    "pass@k baseline",
                    "GRPO/RLVR",
                    "holdout/comparison/canary gates",
                ],
            },
            {
                "id": "reward_model_lane",
                "steps": [
                    "reward examples",
                    "strict reward validation",
                    "fixture reward-model smoke",
                    "reward-model training plan",
                    "heldout reward eval",
                    "best-of-N/rejection control",
                ],
            },
            {
                "id": "dppo_backend",
                "steps": [
                    "served rollouts",
                    "DPPO replay",
                    "train-logprob enrichment",
                    "smoke bundle",
                    "one-step backend smoke",
                ],
            },
            {
                "id": "jepa_world_model",
                "steps": [
                    "world_model replay",
                    "ECHO/RWML backend smoke",
                    "diagnostic quality",
                    "heldout correlation",
                ],
            },
        ],
        "ecosystem_methods": [
            {
                "id": "ppo",
                "support_level": "backend_candidate",
                "where": ["TRL", "verl", "OpenRLHF"],
                "bashgym_position": "Use only behind environment/replay/eval contracts; GRPO/DPPO remain the primary terminal-RL paths.",
            },
            {
                "id": "rloo_reinforce_family",
                "support_level": "backend_candidate",
                "where": ["OpenRLHF"],
                "bashgym_position": "Potential external backend algorithm family, not a first-class BashGym workflow yet.",
            },
            {
                "id": "orpo_kto_ipo_simpo",
                "support_level": "preference_ecosystem_reference",
                "where": ["Unsloth", "Axolotl"],
                "bashgym_position": "Useful recipe/export candidates after SFT; DPO is the first-class preference path today.",
            },
            {
                "id": "gdpo_ebft",
                "support_level": "experimental_ecosystem_reference",
                "where": ["Axolotl"],
                "bashgym_position": "Track for future config import/export; do not advertise as a stable BashGym training path.",
            },
            {
                "id": "multimodal_rl",
                "support_level": "ecosystem_reference",
                "where": ["SkyRL"],
                "bashgym_position": "Relevant to future multimodal agents; current BashGym terminal gym is text/shell centered.",
            },
        ],
        "minimum_promotion_evidence": [
            "heldout trace eval is not worse than baseline",
            "environment pass@k improves or meets threshold",
            "grouped holdout gate passes",
            "base-vs-candidate comparison passes when available",
            "spurious-reward controls and tamper canaries stay clear",
            "reward-model runs attach strict reward examples plus heldout accuracy, calibration, and bias checks",
            "Session Distillation runs attach valid records, masked-loss metrics, and heldout recovery behavior",
            "external benchmark evidence is attached for broad claims",
            "DPPO/ECHO/RWML runs preserve smoke readiness and backend logs",
            "world-model quality remains diagnostic until correlated with pass@k and safety",
        ],
        "source_refs": [
            {
                "id": "trl",
                "url": "https://huggingface.co/docs/trl/en/index",
                "claim": "SFT, GRPO, DPO, reward modeling, and related post-training trainers.",
            },
            {
                "id": "unsloth",
                "url": "https://unsloth.ai/docs",
                "claim": "Efficient open-model training with SFT, preference optimization, and RL/GRPO materials.",
            },
            {
                "id": "verl",
                "url": "https://verl.readthedocs.io/",
                "claim": "Flexible LLM post-training framework for PPO/GRPO-style RL dataflows.",
            },
            {
                "id": "skyrl",
                "url": "https://skyrl.readthedocs.io/",
                "claim": "Full-stack RL library for modular LLM training and agent workloads.",
            },
            {
                "id": "openrlhf",
                "url": "https://openrlhf.readthedocs.io/",
                "claim": "Distributed RLHF/RLVR backend with PPO, GRPO, RLOO, and REINFORCE-family algorithms.",
            },
            {
                "id": "axolotl",
                "url": "https://docs.axolotl.ai/docs/rlhf.html",
                "claim": "YAML-first RLHF/preference ecosystem with DPO, IPO, KTO, ORPO, GRPO, GDPO, and EBFT references.",
            },
            {
                "id": "qwen",
                "url": "https://huggingface.co/collections/Qwen/qwen36",
                "claim": "Qwen3.6 checkpoints are current Qwen-family candidates; BashGym's qwen3 profile is a family compatibility profile, not a single pinned checkpoint.",
            },
        ],
    }


def _emit(payload: dict[str, Any], *, as_json: bool) -> int:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    print(payload.get("title", "BashGym"))
    for key, value in payload.items():
        if key == "title":
            continue
        if isinstance(value, (dict, list)):
            print(f"{key}: {json.dumps(value, indent=2, sort_keys=True)}")
        else:
            print(f"{key}: {value}")
    return 0


def _doc_entries() -> list[dict[str, Any]]:
    entries = []
    for topic, meta in DOCS.items():
        path = _training_doc_path(meta)
        entries.append(
            {
                "topic": topic,
                "path": str(path),
                "exists": path.exists(),
                "summary": meta["summary"],
            }
        )
    return entries


def _training_doc_path(meta: dict[str, str]) -> Path:
    """Resolve docs from a checkout first, then wheel-installed shared data."""

    checkout_path = REPO_ROOT / meta["path"]
    if checkout_path.exists():
        return checkout_path
    return INSTALLED_TRAINING_DOCS_DIR / Path(meta["path"]).name


def cmd_manifest(args: argparse.Namespace) -> int:
    payload = {
        "title": "BashGym Agent Manifest",
        "ok": True,
        "commands": {
            "init": "Initialize or resume local service access, pairing and agent skills.",
            "doctor": "Report tested service facts and preparation readiness.",
            "environments build-coding": "Build versioned authored coding and recovery task fixtures.",
            "environments inspect-coding": "Verify task provenance and train/dev/confirmation splits.",
            "environments export-nemo": "Package the coding tasks for a pinned NeMo Gym and Docker target.",
            "manifest": "Show agent-readable command and docs map.",
            "workspace context": "Read the live sanitized workspace canvas context.",
            "workspace emit": "Emit a semantic canvas intent for dynamic node creation.",
            "operator skills install": (
                "Install the reviewed BashGym skill bundle into one supported agent host."
            ),
            "operator skills check": (
                "Verify the active host copy and install receipt without changing it."
            ),
            "campaign list": "List capability-scoped experiment campaigns.",
            "campaign templates": "List source-managed campaign templates.",
            "campaign inspect-model-artifact": (
                "Inspect one operator-selected local model snapshot for training readiness."
            ),
            "campaign control-smoke": (
                "Run the durable AutoResearch control path without a GPU or API key."
            ),
            "campaign provision-local-operator": (
                "Provision one local human operator credential by opaque secret reference."
            ),
            "campaign setup-context": (
                "Discover registered AutoResearch choices and resume a sealed setup session."
            ),
            "campaign setup-step": "Persist one ordered guided-setup choice.",
            "campaign setup-doctor": "Run read-only readiness checks on a setup draft.",
            "campaign setup-validate": "Seal an exact launch-ready setup draft.",
            "campaign setup-create": (
                "Atomically create a READY campaign without starting compute."
            ),
            "campaign status": "Read one campaign aggregate and its next valid action.",
            "campaign control-room": (
                "Read the authoritative visual campaign snapshot for native agent goals and resume."
            ),
            "campaign autoresearch": "Read durable AutoResearch state and decisions.",
            "campaign manifest": "Read one immutable campaign manifest revision.",
            "campaign evidence": "Read the bounded planner-safe evidence snapshot.",
            "campaign artifacts": "List bounded campaign artifact metadata.",
            "campaign study status": "Read one persisted study and its current stage status.",
            "campaign attempts": "List persisted execution attempts for a campaign.",
            "campaign comparisons": "List persisted development comparisons for a campaign.",
            "campaign events": "Read a cursor-bounded campaign event stream.",
            "campaign metrics": "Read one bounded, source-specific training metric series.",
            "campaign create": "Create from an approved template or typed JSON manifest.",
            "campaign revise": "Create an immutable manifest revision.",
            "campaign propose": "Submit a falsifiable typed study proposal.",
            "campaign start": "Start a ready campaign with optimistic concurrency.",
            "campaign advance": "Request one deterministic controller advance.",
            "campaign pause": "Pause campaign scheduling with a recorded reason.",
            "campaign resume": "Resume a paused campaign with optimistic concurrency.",
            "campaign cancel": "Cancel a campaign with a recorded reason.",
            "campaign conclude": "Conclude a campaign without promotion.",
            "campaign retry": "Request a policy-bounded action retry.",
            "campaign protected-lease": "Request the protected evaluation lease.",
            "campaign promote": "Compute and persist a champion decision.",
            "campaign export": "Request reproducible campaign report artifacts.",
            "research prepare": (
                "Resume guided AutoResearch preparation without starting compute."
            ),
            "research onboard": (
                "Prepare model, services, bindings, and one READY campaign from a reviewed contract."
            ),
            "research context": "Collect bounded citations for one proposed experiment.",
            "research state": (
                "Read one campaign as a native-agent goal brief and Markdown progress view."
            ),
            "research failures": "Compare bounded evaluator-authored failure categories.",
            "research wait": "Wait for the next campaign change or agent action.",
            "research start": "Start an explicitly prepared AutoResearch campaign.",
            "research submit-iteration": (
                "Submit one baseline or candidate iteration through the campaign authority."
            ),
            "research clone-study": (
                "Prefill a new proposal from a persisted study; submit it with research submit-iteration"
            ),
            "research conclude-family": (
                "Record an evidence-bound conclusion for a completed hypothesis family."
            ),
            "research report": "Request reproducible AutoResearch report artifacts.",
            "service status": "Read resident API and worker liveness without opening the UI.",
            "ledger projects": "List isolated ML projects in the authorized workspace.",
            "ledger context": "Read one project's structured status, health, and evidence context.",
            "ledger runs": "List official run identities and lineage for one project.",
            "ledger run": "Inspect one run with attempts, evaluations, and artifacts.",
            "ledger trend": "Read a bounded metric series and deterministic trend summary.",
            "ledger evaluations": "List comparable evaluation records for one project.",
            "ledger compare": "Compare runs only across identical evaluation-suite contracts.",
            "ledger events": "Read the cursor-based GBrain/cloud sync envelope.",
            "ledger health": "Check local ledger integrity, migration, WAL, and record health.",
            "training start": "Start a tracked training run through the BashGym API.",
            "training compare-recipes": "Compare explicitly measured optimization runs with identical contracts.",
            "designer start": "Start a tracked Data Designer generation job.",
            "designer status": "Read active or recent Data Designer jobs.",
            "training docs": "List or read training docs by topic.",
            "training capabilities": "Show structured training/eval/backend capability matrix.",
            "training plan": "Recommend starting settings and metrics for a strategy.",
            "training analyze": "Analyze training metrics, DPPO replay, and release evidence.",
            "training smoke-bundle": "Prepare DPPO/ECHO/RWML backend-smoke readiness artifacts.",
            "training runcard": "Create, validate, or attach evidence to a reproducible run card.",
            "training dpo-pairs": "Validate DPO/preference pair artifacts before serious runs.",
            "training reward-examples": "Validate RM/ORM/PRM reward example artifacts.",
            "training reward-model": "Run a dependency-free reward-model fixture smoke.",
            "training reward-eval": "Evaluate reward-model predictions and emit evidence metrics.",
            "sources list": "List curated public training/eval sources.",
            "sources inspect": "Inspect one source card and its guardrails.",
            "sources recommend": "Recommend sources for a domain and training/eval goal.",
            "sources fetch": "Fetch Hugging Face-backed source records into local JSONL.",
            "sources prepare": "Write a source manifest or convert local/fetched records into artifacts.",
            "compute targets": "List local, private, and cloud GPU dry-run targets.",
            "compute preflight": "Run non-invasive compute target readiness checks.",
            "compute launch": "Generate a dry-run provider launch plan.",
            "replay summarize": "Summarize DPPO replay JSONL, including world-model coverage.",
            "replay scrub": "Redact secrets and summarize long stdout/stderr in trace replay files.",
            "serve": "Start the existing BashGym FastAPI backend.",
        },
        "docs": _doc_entries(),
        "next": [
            {
                "reason": "Read the strategy guide before changing run settings.",
                "command": "bashgym training docs --topic strategy --json",
            },
            {
                "reason": "Generate a starter run config.",
                "command": "bashgym training plan --strategy sft --json",
            },
            {
                "reason": "Inspect curated public data/eval sources.",
                "command": "bashgym sources list --json",
            },
            {
                "reason": "Check compute targets before remote or cloud training.",
                "command": "bashgym compute targets --json",
            },
        ],
    }
    return _emit(payload, as_json=args.json)


def cmd_training_capabilities(args: argparse.Namespace) -> int:
    payload = {
        "title": "BashGym Training Capability Matrix",
        "ok": True,
        **_capability_matrix(),
        "docs": [{"topic": "strategy", "path": str(REPO_ROOT / DOCS["strategy"]["path"])}],
        "next": [
            {
                "reason": "Generate settings for a selected strategy.",
                "command": "bashgym training plan --strategy sft --json",
            },
            {
                "reason": "Read the training strategy guide.",
                "command": "bashgym training docs --topic strategy --json",
            },
        ],
    }
    return _emit(payload, as_json=args.json)


def cmd_training_docs(args: argparse.Namespace) -> int:
    if args.topic:
        topic = args.topic
        if topic not in DOCS:
            choices = sorted(DOCS)
            raise SystemExit(f"unknown topic {args.topic!r}; choose {', '.join(choices)}")
        meta = DOCS[topic]
        path = _training_doc_path(meta)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        payload = {
            "title": f"BashGym Training Docs: {topic}",
            "ok": path.exists(),
            "topic": topic,
            "requested_topic": args.topic,
            "path": str(path),
            "summary": meta["summary"],
            "content": text if args.include_content or args.json else "",
            "next": [{"reason": "Pick a strategy.", "command": "bashgym training plan --json"}],
        }
        return _emit(payload, as_json=args.json)

    payload = {
        "title": "BashGym Training Docs",
        "ok": True,
        "docs": _doc_entries(),
        "next": [
            {
                "reason": "Read the compact glossary.",
                "command": "bashgym training docs --topic glossary --json",
            }
        ],
    }
    return _emit(payload, as_json=args.json)


def _setting_help(recipe: TrainingRecipe) -> list[dict[str, str]]:
    help_rows: list[dict[str, str]] = []
    for setting in recipe.starting_settings:
        guide = SETTING_GUIDANCE.get(setting)
        if guide is None:
            continue
        help_rows.append({"setting": setting, **guide})
    return help_rows


def _metric_guide(recipe: TrainingRecipe) -> list[dict[str, str]]:
    aliases = {
        "heldout_behavior": "heldout_pass@k",
        "heldout_pass@k": "heldout_pass@k",
    }
    guide_rows: list[dict[str, str]] = []
    for metric in recipe.watch:
        guide = METRIC_GUIDANCE.get(metric) or METRIC_GUIDANCE.get(aliases.get(metric, ""))
        if guide is None:
            continue
        guide_rows.append({"metric": metric, **guide})
    return guide_rows


def cmd_training_plan(args: argparse.Namespace) -> int:
    recipe = _recipe(args.strategy, args.hardware, args.data)
    payload = {
        "title": f"BashGym Training Plan: {recipe.strategy}",
        "ok": True,
        "strategy": recipe.strategy,
        "hardware": args.hardware,
        "data": args.data,
        "when_to_use": recipe.when_to_use,
        "starting_settings": recipe.starting_settings,
        "settings_help": _setting_help(recipe),
        "watch": recipe.watch,
        "metric_guide": _metric_guide(recipe),
        "recommended_next_steps": recipe.next_steps,
        "readiness_ladder": _readiness_ladder(recipe),
        "adjustment_rules": _adjustment_rules(recipe),
        "docs": [
            {"topic": topic, "path": str(REPO_ROOT / DOCS[topic]["path"])} for topic in recipe.docs
        ],
        "next": [{"reason": reason, "command": command} for reason, command in _plan_next(recipe)],
    }
    return _emit(payload, as_json=args.json)


def cmd_training_analyze(args: argparse.Namespace) -> int:
    if args.run_id is None and args.metrics is None:
        raise SystemExit("training analyze requires --run-id or --metrics")
    analysis = analyze_run_artifacts(
        run_id=args.run_id,
        models_dir=Path(args.models_dir) if args.models_dir else None,
        metrics_path=args.metrics,
        replay_path=args.replay,
        release_evidence_path=args.release_evidence,
        smoke_bundle_path=args.smoke_bundle,
    )
    payload = {
        "title": "BashGym Training Analysis",
        **analysis,
    }
    return _emit(payload, as_json=args.json)


def cmd_training_smoke_bundle(args: argparse.Namespace) -> int:
    report = prepare_backend_smoke_bundle(
        BackendSmokeBundleConfig(
            replay_path=Path(args.replay),
            output_dir=Path(args.output_dir),
            base_model=args.base_model,
            backend=args.backend,
            max_steps=args.max_steps,
            n_gpus_per_node=args.n_gpus_per_node,
            echo_enabled=not args.disable_echo,
            rwml_enabled=not args.disable_rwml,
            rwml_embedding_model=args.rwml_embedding_model,
            command_template=args.command_template,
            write_script=not args.no_script,
        )
    )
    payload = {
        "title": "BashGym Backend Smoke Bundle",
        **report,
    }
    return _emit(payload, as_json=args.json)


def cmd_training_session_records_build(args: argparse.Namespace) -> int:
    from bashgym.factory.session_distillation import (
        build_session_distillation_records_from_traces,
        save_session_distillation_records,
        validate_session_distillation_records,
    )

    records = build_session_distillation_records_from_traces(
        args.traces_dir,
        min_confidence=args.min_confidence,
        source_split=args.split or "",
        limit=args.limit,
    )
    payloads = [record.to_dict() for record in records]
    validation_errors = validate_session_distillation_records(payloads)

    written = None
    if records and not validation_errors:
        written = str(save_session_distillation_records(records, args.out))

    payload = {
        "title": "BashGym Session Distillation Records",
        "ok": bool(records) and not validation_errors,
        "traces_dir": str(args.traces_dir),
        "record_count": len(records),
        "output_path": written,
        "min_confidence": args.min_confidence,
        "validation_errors": validation_errors,
    }
    return _emit(payload, as_json=args.json)


def cmd_training_runcard_create(args: argparse.Namespace) -> int:
    card = create_run_card(
        run_id=args.run_id,
        training_method=args.training_method,
        base_model=args.base_model,
        compute_target_id=args.compute_target,
        training_plan_path=args.training_plan,
        source_manifest_path=args.source_manifest,
        preference_pairs_path=args.preference_pairs,
        reward_examples_path=args.reward_examples,
        reward_eval_path=args.reward_eval,
        dataset_card_path=args.dataset_card,
        backend=args.backend,
        metrics_path=args.metrics,
        release_evidence_path=args.release_evidence,
        smoke_bundle_path=args.smoke_bundle,
        session_distillation_records_path=args.session_distillation_records,
        session_distillation_metrics_path=args.session_distillation_metrics,
        session_distillation_reader_model=args.reader_model,
        session_distillation_confidence_threshold=args.confidence_threshold,
        session_distillation_hint_policy=args.hint_policy,
        session_distillation_mask_policy=args.mask_policy,
        session_distillation_target_token_count=args.target_token_count,
        claim_tier=args.claim_tier,
        thresholds=parse_thresholds(args.threshold),
        outputs=args.output_artifact or [],
        known_limitations=args.known_limitation or [],
        decision=args.decision,
        include_git=not args.no_git,
    )
    written = write_run_card(card, args.output)
    validation = (
        validate_run_card_file(written["path"], promotion=True)
        if args.promotion
        else {
            "findings": card.validation_findings(),
            "artifact_status": [],
            "promotion_explanation": explain_run_card_promotion(
                card,
                card.validation_findings(),
            ),
        }
    )
    findings = validation["findings"]
    payload = {
        "title": "BashGym Run Card",
        "ok": not any(finding["level"] == "fail" for finding in findings),
        "schema_version": "bashgym.run_card_result.v1",
        **written,
        "findings": findings,
        "artifact_status": validation["artifact_status"],
        "promotion_explanation": validation["promotion_explanation"],
    }
    return _emit(payload, as_json=args.json)


def cmd_training_runcard_validate(args: argparse.Namespace) -> int:
    validation = validate_run_card_file(args.path, promotion=args.promotion)
    findings = validation["findings"]
    payload = {
        "title": "BashGym Run Card Validation",
        "ok": not any(finding["level"] == "fail" for finding in findings),
        "schema_version": "bashgym.run_card_validation.v1",
        "path": args.path,
        "run_card": validation["run_card"],
        "findings": findings,
        "artifact_status": validation["artifact_status"],
        "promotion_explanation": validation["promotion_explanation"],
    }
    _emit(payload, as_json=args.json)
    return 0 if payload["ok"] else 2


def cmd_training_runcard_attach_evidence(args: argparse.Namespace) -> int:
    written = attach_run_card_evidence(
        args.path,
        metrics_path=args.metrics,
        release_evidence_path=args.release_evidence,
        preference_pairs_path=args.preference_pairs,
        reward_examples_path=args.reward_examples,
        reward_eval_path=args.reward_eval,
        smoke_bundle_path=args.smoke_bundle,
        session_distillation_records_path=args.session_distillation_records,
        session_distillation_metrics_path=args.session_distillation_metrics,
        claim_tier=args.claim_tier,
        output_path=args.output,
    )
    card = read_run_card(written["path"])
    validation = (
        validate_run_card_file(written["path"], promotion=True)
        if args.promotion
        else {
            "findings": card.validation_findings(),
            "artifact_status": [],
            "promotion_explanation": explain_run_card_promotion(
                card,
                card.validation_findings(),
            ),
        }
    )
    findings = validation["findings"]
    payload = {
        "title": "BashGym Run Card Evidence",
        "ok": not any(finding["level"] == "fail" for finding in findings),
        "schema_version": "bashgym.run_card_result.v1",
        **written,
        "findings": findings,
        "artifact_status": validation["artifact_status"],
        "promotion_explanation": validation["promotion_explanation"],
    }
    return _emit(payload, as_json=args.json)


def cmd_training_dpo_pairs_validate(args: argparse.Namespace) -> int:
    validation = validate_preference_pairs_file(
        args.path,
        strict=args.strict,
        max_length_ratio=args.max_length_ratio,
    )
    payload = {
        "title": "BashGym DPO Pair Validation",
        **validation,
    }
    _emit(payload, as_json=args.json)
    return 0 if validation["ok"] else 2


def cmd_training_reward_examples_validate(args: argparse.Namespace) -> int:
    validation = validate_reward_examples_file(
        args.path,
        strict=args.strict,
    )
    payload = {
        "title": "BashGym Reward Example Validation",
        **validation,
    }
    _emit(payload, as_json=args.json)
    return 0 if validation["ok"] else 2


def cmd_training_reward_eval_evaluate(args: argparse.Namespace) -> int:
    evaluation = evaluate_reward_model_file(
        args.path,
        split=args.split,
        calibration_bins=args.calibration_bins,
    )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evaluation, indent=2, sort_keys=True), encoding="utf-8")
        evaluation["output_path"] = str(output_path)
    payload = {
        "title": "BashGym Reward Model Eval",
        **evaluation,
        "next": [
            {
                "reason": "Attach reward eval evidence to a RunCard.",
                "command": "bashgym training runcard attach-evidence <run_card.json> --reward-eval <reward_eval.json> --promotion --json",
            }
        ],
    }
    _emit(payload, as_json=args.json)
    return 0 if payload["ok"] else 2


def cmd_training_reward_model_smoke(args: argparse.Namespace) -> int:
    report = train_reward_model_fixture_file(
        args.path,
        output_dir=args.output_dir,
        train_split=args.train_split,
        eval_split=args.eval_split,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
        max_features=args.max_features,
        calibration_bins=args.calibration_bins,
        strict=not args.lightweight,
    )
    reward_eval_path = report.get("artifacts", {}).get("reward_eval_path")
    payload = {
        "title": "BashGym Reward Model Fixture Smoke",
        **report,
        "next": [
            {
                "reason": "Attach reward-model fixture evidence to a RunCard.",
                "command": (
                    "bashgym training runcard attach-evidence <run_card.json> "
                    f"--reward-eval {reward_eval_path or '<reward_eval.json>'} --promotion --json"
                ),
            },
            {
                "reason": "Keep this as a contract smoke before a real TRL/OpenRLHF reward backend.",
                "command": "bashgym training docs --topic strategy --json",
            },
        ],
    }
    _emit(payload, as_json=args.json)
    return 0 if payload["ok"] else 2


def cmd_compute_targets(args: argparse.Namespace) -> int:
    payload = {
        "title": "BashGym Compute Targets",
        "ok": True,
        "schema_version": "bashgym.compute_targets.v1",
        "targets": [target.to_dict() for target in list_compute_targets()],
        "next": [
            {
                "reason": "Run a non-invasive preflight before launching.",
                "command": "bashgym compute preflight --target private_gpu --json",
            }
        ],
    }
    return _emit(payload, as_json=args.json)


def cmd_compute_preflight(args: argparse.Namespace) -> int:
    try:
        target = get_compute_target(args.target)
    except KeyError as exc:
        raise SystemExit(f"unknown compute target {args.target!r}") from exc
    payload = {
        "title": "BashGym Compute Preflight",
        "ok": True,
        **preflight_compute_target(target),
    }
    return _emit(payload, as_json=args.json)


def cmd_compute_launch(args: argparse.Namespace) -> int:
    if not args.dry_run:
        raise SystemExit("compute launch currently supports --dry-run only")
    try:
        target = get_compute_target(args.target)
    except KeyError as exc:
        raise SystemExit(f"unknown compute target {args.target!r}") from exc
    payload = {
        "title": "BashGym Compute Launch Plan",
        "ok": True,
        **launch_plan(target, plan_path=args.plan),
    }
    return _emit(payload, as_json=args.json)


def cmd_sources_list(args: argparse.Namespace) -> int:
    errors = validate_catalog()
    payload = {
        "title": "BashGym Source Library",
        "ok": not errors,
        "schema_version": "bashgym.source_catalog.v1",
        "count": len(list_sources()),
        "sources": [card.to_dict() for card in list_sources()],
        "validation_errors": errors,
        "next": [
            {
                "reason": "Inspect one source before preparing artifacts.",
                "command": "bashgym sources inspect harbor_terminal_bench --json",
            },
            {
                "reason": "Recommend training-eligible preference sources.",
                "command": "bashgym sources recommend --goal dpo --json",
            },
        ],
    }
    return _emit(payload, as_json=args.json)


def cmd_sources_inspect(args: argparse.Namespace) -> int:
    try:
        card = get_source(args.source_id)
    except KeyError as exc:
        raise SystemExit(f"unknown source {args.source_id!r}") from exc
    payload = {
        "title": f"BashGym Source: {card.name}",
        "ok": not card.validation_errors(),
        "schema_version": "bashgym.source_card.v1",
        "source": card.to_dict(),
        "validation_errors": card.validation_errors(),
    }
    return _emit(payload, as_json=args.json)


def cmd_sources_recommend(args: argparse.Namespace) -> int:
    payload = {
        "title": "BashGym Source Recommendations",
        "ok": True,
        "schema_version": "bashgym.source_recommendations.v1",
        "domain": args.domain,
        "goal": args.goal,
        "recommendations": recommend_sources(
            domain=args.domain,
            goal=args.goal,
            include_eval_only=args.include_eval_only,
        ),
    }
    return _emit(payload, as_json=args.json)


def cmd_sources_fetch(args: argparse.Namespace) -> int:
    try:
        card = get_source(args.source_id)
    except KeyError as exc:
        raise SystemExit(f"unknown source {args.source_id!r}") from exc
    payload = {
        "title": "BashGym Source Fetch",
        **fetch_source_records(
            card,
            output_dir=args.output_dir,
            split=args.split,
            subset=args.subset,
            revision=args.revision,
            limit=args.limit,
            approval_reason=args.approval_reason,
            force_refresh=args.force_refresh,
        ),
    }
    if not payload["ok"]:
        payload["next"] = [
            {
                "reason": "Use local JSON/JSONL records when a source card has no Hugging Face dataset.",
                "command": "bashgym sources prepare SOURCE_ID --input records.jsonl --output-dir data/sources/out --json",
            }
        ]
    _emit(payload, as_json=args.json)
    return 0 if payload["ok"] else 2


def cmd_sources_prepare(args: argparse.Namespace) -> int:
    try:
        card = get_source(args.source_id)
    except KeyError as exc:
        raise SystemExit(f"unknown source {args.source_id!r}") from exc
    input_path = args.input
    fetch_report = None
    if args.fetch:
        if args.input:
            raise SystemExit("sources prepare --fetch cannot be combined with --input")
        if not args.output_dir:
            raise SystemExit("sources prepare --fetch requires --output-dir")
        fetch_report = fetch_source_records(
            card,
            output_dir=args.output_dir,
            split=args.split,
            subset=args.subset,
            revision=args.revision,
            limit=args.limit if args.limit is not None else DEFAULT_SOURCE_FETCH_LIMIT,
            approval_reason=args.fetch_approval_reason,
            force_refresh=args.force_refresh,
        )
        if not fetch_report["ok"]:
            payload = {"title": "BashGym Source Fetch", **fetch_report}
            _emit(payload, as_json=args.json)
            return 2
        input_path = fetch_report["records_path"]
    if input_path:
        if not args.output_dir:
            raise SystemExit("sources prepare --input requires --output-dir")
        payload = {
            "title": "BashGym Source Artifacts",
            **prepare_source_artifacts(
                card,
                goal=args.goal,
                input_path=input_path,
                output_dir=args.output_dir,
                allow_eval_only=args.allow_eval_only,
                override_reason=args.override_reason,
                limit=args.limit,
            ),
        }
        if fetch_report:
            payload["fetch_report"] = fetch_report
    else:
        manifest = prepare_source_manifest(
            card,
            goal=args.goal,
            output_dir=args.output_dir,
            allow_eval_only=args.allow_eval_only,
            override_reason=args.override_reason,
        )
        payload = {
            "title": "BashGym Source Manifest",
            "ok": manifest["use_verdict"]["ok"],
            **manifest,
        }
    if not payload["ok"]:
        payload["next"] = [
            {
                "reason": "Pick a training-eligible source or keep this benchmark eval-only.",
                "command": "bashgym sources recommend --goal evaluation --include-eval-only --json",
            }
        ]
    _emit(payload, as_json=args.json)
    return 0 if payload["ok"] else 2


def _plan_next(recipe: TrainingRecipe) -> list[tuple[str, str]]:
    if recipe.strategy == "reward-model":
        return [
            (
                "Validate reward-model artifacts.",
                "bashgym training reward-examples validate reward_examples.jsonl --strict --json",
            ),
            (
                "Run a fixture reward-model smoke.",
                "bashgym training reward-model smoke reward_examples.jsonl --output-dir data/reward-model-smokes/latest --json",
            ),
            (
                "Review reward-model method details.",
                "bashgym training docs --topic strategy --json",
            ),
        ]
    if recipe.strategy == "world-model":
        return [
            ("Inspect world-model docs.", "bashgym training docs --topic world-models --json"),
            (
                "Summarize an enriched replay.",
                "bashgym replay summarize data/dppo_replay/latest.jsonl --json",
            ),
        ]
    if recipe.strategy == "grpo":
        return [
            (
                "Check zero-std and pass@k diagnostics.",
                "bashgym training docs --topic metrics --json",
            ),
            (
                "Inspect world-model setup if using DPPO replay.",
                "bashgym training plan --strategy world-model --json",
            ),
        ]
    return [("Review strategy details.", f"bashgym training docs --topic {recipe.docs[0]} --json")]


def cmd_replay_summarize(args: argparse.Namespace) -> int:
    records = read_dppo_replay_jsonl(args.path)
    summary = summarize_dppo_replay_records(records)
    payload = {
        "title": "BashGym DPPO Replay Summary",
        "ok": True,
        "path": str(Path(args.path).resolve()),
        "summary": summary,
        "next": [
            {
                "reason": "Understand world-model replay metrics.",
                "command": "bashgym training docs --topic world-models --json",
            }
        ],
    }
    return _emit(payload, as_json=args.json)


def cmd_replay_scrub(args: argparse.Namespace) -> int:
    try:
        report = scrub_trace_replay_file(
            args.path,
            output_path=args.output,
            max_output_chars=args.max_output_chars,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        payload = {
            "title": "BashGym Replay Scrub",
            "ok": False,
            "error": str(exc),
            "next": [
                {
                    "reason": "Pass a JSON or JSONL trace/replay file.",
                    "command": "bashgym replay scrub trace.json --output trace.scrubbed.json --json",
                }
            ],
        }
        _emit(payload, as_json=args.json)
        return 2

    payload = {
        "title": "BashGym Replay Scrub",
        **report,
        "next": [
            {
                "reason": "Use scrubbed traces for review, public examples, and training data QA.",
                "command": "bashgym training docs --topic strategy --json",
            }
        ],
    }
    return _emit(payload, as_json=args.json)


def cmd_serve(args: argparse.Namespace) -> int:
    from bashgym.main import main as serve_main

    server_args: list[str] = []
    if args.host is not None:
        server_args.extend(["--host", args.host])
    if args.port is not None:
        server_args.extend(["--port", str(args.port)])
    if args.reload:
        server_args.append("--reload")
    if args.workers is not None:
        server_args.extend(["--workers", str(args.workers)])
    if args.log_level is not None:
        server_args.extend(["--log-level", args.log_level])
    if args.env_file is not None:
        server_args.extend(["--env-file", args.env_file])

    extra_args = list(args.server_args or [])
    if extra_args[:1] == ["--"]:
        extra_args = extra_args[1:]
    server_args.extend(extra_args)

    old_argv = sys.argv[:]
    try:
        sys.argv = ["bashgym serve", *server_args]
        serve_main()
    finally:
        sys.argv = old_argv
    return 0


def _workspace_api_base(args: argparse.Namespace) -> str:
    raw = getattr(args, "api_base", None) or os.environ.get("BASHGYM_API_BASE")
    if not raw:
        from bashgym.config import get_bashgym_dir
        from bashgym.studio import read_profile

        profile = read_profile(get_bashgym_dir())
        raw = profile["api_base"] if profile else "http://localhost:8003/api"
    return _normalize_api_base(raw)


class ApiRequestError(RuntimeError):
    """Bounded transport failure; a lost response does not prove request rejection."""

    def __init__(self, code: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": str(self),
            "status_code": self.status_code,
            "outcome": "unknown",
            "next_action": (
                "Run bashgym doctor --json to check service access and authentication. "
                "Read current job or campaign state before retrying a state-changing request."
            ),
        }


def _workspace_http_json(
    args: argparse.Namespace,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> Any:
    data = None
    headers = {
        "Content-Type": "application/json",
        "X-Requested-With": "XMLHttpRequest",
    }
    if os.environ.get("BASHGYM_TERMINAL_ID"):
        headers["X-BashGym-Origin-Terminal"] = os.environ["BASHGYM_TERMINAL_ID"]
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    base_url = _workspace_api_base(args)
    normalized_path = path
    if base_url.endswith("/api") and (path == "/api" or path.startswith("/api/")):
        normalized_path = path.removeprefix("/api") or "/"
    url = f"{base_url}{normalized_path}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _open_api_url(req, timeout=15) as resp:
            body = resp.read().decode("utf-8")
            content_type = resp.headers.get("Content-Type", "")
            if "json" in content_type:
                return json.loads(body)
            return body
    except urllib.error.HTTPError as exc:
        raise ApiRequestError(
            "api_http_error",
            f"{method} API request failed with HTTP {exc.code}.",
            status_code=exc.code,
        ) from exc
    except TimeoutError as exc:
        raise ApiRequestError(
            "api_request_timeout", "The BashGym API did not respond before the request deadline."
        ) from exc
    except (urllib.error.URLError, ConnectionError) as exc:
        raise ApiRequestError(
            "api_connection_unavailable", "The BashGym API connection is unavailable."
        ) from exc


def _run_packaged_operator_script(script_name: str, arguments: list[str]) -> int:
    allowed_scripts = {"curate_activity.py", "gbrain_bridge.py", "operator_context.py"}
    if script_name not in allowed_scripts:
        raise RuntimeError("packaged BashGym operator script is not allowlisted")
    skill_root = Path(__file__).resolve().parents[1] / "assistant" / "workspace" / "skills"
    script_path = skill_root / "bashgym-operator" / "scripts" / script_name
    if not script_path.is_file():
        raise RuntimeError("packaged BashGym operator context is unavailable")
    spec = importlib.util.spec_from_file_location("bashgym_packaged_operator_context", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("packaged BashGym operator context is unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return int(module.run(arguments))
    finally:
        sys.modules.pop(spec.name, None)


def cmd_operator(args: argparse.Namespace) -> int:
    arguments = [args.operator_command]
    if args.operator_command == "context":
        arguments.extend(["--workspace-id", args.workspace_id])
        if args.project:
            arguments.extend(["--project", args.project])
        arguments.extend(["--limit", str(args.limit)])
    elif args.operator_command == "workspace":
        arguments.extend(
            [
                "--workspace-id",
                args.workspace_id,
                "--format",
                args.format,
            ]
        )
        if args.api_base:
            arguments.extend(["--api-base", args.api_base])
    elif args.operator_command == "ledger":
        arguments.extend(["--workspace-id", args.workspace_id])
        if args.project_id:
            arguments.extend(["--project-id", args.project_id])
        arguments.extend(["--limit", str(args.limit)])
    elif args.operator_command == "curate":
        arguments = [args.curate_command, args.input, "--output-root", args.output_root]
        if args.include_active_runs:
            arguments.append("--include-active-runs")
        return _run_packaged_operator_script("curate_activity.py", arguments)
    elif args.operator_command == "gbrain-bridge":
        arguments = ["--profile", args.profile, args.bridge_command]
        if args.bridge_command == "publish":
            arguments.extend(["--file", args.file, "--relative", args.relative])
            if args.execute:
                arguments.append("--execute")
            if args.sync:
                arguments.append("--sync")
        return _run_packaged_operator_script("gbrain_bridge.py", arguments)
    return _run_packaged_operator_script("operator_context.py", arguments)


def cmd_operator_skills(args: argparse.Namespace) -> int:
    from bashgym.operator_skills import check_skills, install_skills

    if args.skills_command == "install":
        result = install_skills(host=args.host)
    else:
        result = check_skills(host=args.host)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verified"] else 2


def _nonblank_identifier(value: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise argparse.ArgumentTypeError("identifier cannot be blank")
    return normalized


def _portable_api_path(raw_path: str, query_arguments: Sequence[str] = ()) -> str:
    parsed = urllib.parse.urlsplit(raw_path)
    if parsed.scheme or parsed.netloc or not parsed.path.startswith("/api/"):
        raise ValueError("API path must be an absolute /api/... path, not a URL")
    if any(part == ".." for part in parsed.path.split("/")):
        raise ValueError("API path cannot contain parent traversal")
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    for argument in query_arguments:
        key, separator, value = argument.partition("=")
        if not separator or not key:
            raise ValueError("--query must use KEY=VALUE")
        query.append((key, value))
    if any(
        re.search(
            r"(?:api[-_]?key|auth|bearer|credential|password|secret|token)",
            key,
            re.IGNORECASE,
        )
        for key, _value in query
    ):
        raise ValueError("credentials and secrets are not allowed in API query arguments")
    encoded_query = urllib.parse.urlencode(query)
    return urllib.parse.urlunsplit(("", "", parsed.path, encoded_query, ""))


def _read_api_json_file(path: Any) -> Any:
    with path.open("rb") as handle:
        content = handle.read(1024 * 1024 + 1)
    if len(content) > 1024 * 1024:
        raise ValueError("API request data file exceeds 1 MiB")
    try:
        text = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("API request data file must be valid UTF-8") from exc
    return json.loads(text)


def cmd_api(args: argparse.Namespace) -> int:
    payload: Any | None = None
    if args.data_file:
        data_path = Path(args.data_file).expanduser()
        payload = _read_api_json_file(data_path)
    if args.method in {"GET", "DELETE"} and payload is not None:
        raise ValueError(f"{args.method} requests cannot include --data-file")
    response = _workspace_http_json(
        args,
        _portable_api_path(args.path, args.query),
        method=args.method,
        payload=payload,
    )
    if isinstance(response, str):
        print(response)
    else:
        print(json.dumps(response, indent=2, sort_keys=True))
    return 0


def cmd_workspace_context(args: argparse.Namespace) -> int:
    format_arg = getattr(args, "format", "json")
    response = _workspace_http_json(args, f"/workspace/context?format={format_arg}")
    if isinstance(response, str):
        print(response)
        return 0
    return _emit(response, as_json=True if args.json else format_arg == "json")


def cmd_workspace_emit(args: argparse.Namespace) -> int:
    terminal_id = os.environ.get("BASHGYM_TERMINAL_ID")
    source = {"kind": args.source_kind}
    if terminal_id:
        source["terminal_id"] = terminal_id
    if args.agent:
        source["agent"] = args.agent

    event: dict[str, Any] = {
        "type": args.event_type,
        "source": source,
        "title": args.title,
        "summary": args.summary,
        "correlation_id": args.correlation_id,
        "entity": {},
        "suggested_nodes": [],
        "relationships": [],
    }
    if args.strategy or args.run_id:
        event["entity"] = {
            "kind": "training_run",
            "strategy": args.strategy,
            "run_id": args.run_id,
        }
    if args.recipe:
        event["suggested_nodes"].append(
            {
                "recipe": args.recipe,
                "title": args.node_title,
                "config": {
                    "strategy": args.strategy,
                    "status": args.node_status,
                    "runId": args.run_id,
                },
            }
        )
        event["relationships"].append(
            {"source": "origin", "target": args.recipe, "type": "initiated"}
        )

    response = _workspace_http_json(args, "/workspace/events", method="POST", payload=event)
    return _emit(response, as_json=True)


def _campaign_api_base(args: argparse.Namespace) -> str:
    return _workspace_api_base(args)


def _campaign_client(args: argparse.Namespace):
    from bashgym.campaigns.client import CampaignApiClient

    return CampaignApiClient(
        api_base=_campaign_api_base(args),
        credential_ref=args.credential_ref,
    )


def _campaign_error(args: argparse.Namespace, exc: Exception) -> int:
    from bashgym.campaigns.client import CampaignClientError

    if isinstance(exc, CampaignClientError):
        error = exc
    else:
        error = CampaignClientError(
            "campaign_cli_invalid",
            "Campaign command input is invalid.",
            status_code=400,
        )
    payload = {
        "title": "BashGym Campaign Error",
        "ok": False,
        "error": error.as_dict(),
    }
    print(f"{error.code}: {error.message}", file=sys.stderr)
    _emit(payload, as_json=bool(args.json))
    return error.exit_code


def _local_runtime_error(args: argparse.Namespace, exc: Exception) -> int:
    """Emit a bounded error contract for local onboarding and service commands."""

    is_onboarding = (
        getattr(args, "command", None) == "research"
        and getattr(args, "research_command", None) == "onboard"
    )
    title = (
        "BashGym AutoResearch Onboarding Error"
        if is_onboarding
        else "BashGym Resident Services Error"
    )
    message = (
        "AutoResearch onboarding could not be completed."
        if is_onboarding
        else "Resident service status could not be read."
    )
    fallback = "autoresearch_onboarding_failed" if is_onboarding else "service_status_failed"
    candidate = str(exc)
    code = candidate if re.fullmatch(r"[a-z][a-z0-9_]{0,127}", candidate) else fallback
    payload = {
        "title": title,
        "ok": False,
        "error": {"code": code, "message": message},
    }
    print(f"{code}: {message}", file=sys.stderr)
    _emit(payload, as_json=bool(getattr(args, "json", False)))
    return 2


def _campaign_request(
    args: argparse.Namespace,
    method: str,
    path: str,
    *,
    query: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float | None = None,
) -> tuple[Any | None, int | None]:
    try:
        return (
            _campaign_client(args).request_json(
                method,
                path,
                query=query,
                payload=payload,
                headers=headers,
                **({"timeout": timeout} if timeout is not None else {}),
            ),
            None,
        )
    except Exception as exc:
        return None, _campaign_error(args, exc)


def _emit_campaign_result(args: argparse.Namespace, response: Any, *, collection: str) -> int:
    if isinstance(response, dict):
        payload = response
    elif isinstance(response, list):
        payload = {"title": f"BashGym Campaign {collection.title()}", collection: response}
    else:
        payload = {"title": "BashGym Campaign", "result": response}
    return _emit(payload, as_json=bool(args.json))


def _quoted_identifier(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def _read_campaign_json(path: str, *, label: str) -> dict[str, Any]:
    """Read one bounded JSON object without treating its content as instructions."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{label} must be a regular file")
    if source.stat().st_size > 8 * 1024 * 1024:
        raise ValueError(f"{label} exceeds the 8 MiB CLI limit")
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _campaign_headers(args: argparse.Namespace) -> dict[str, str]:
    headers = {"Idempotency-Key": args.idempotency_key}
    if args.correlation_id:
        headers["X-Correlation-ID"] = args.correlation_id
    return headers


def _campaign_post(
    args: argparse.Namespace,
    path: str,
    payload: dict[str, Any],
) -> int:
    response, error = _campaign_request(
        args,
        "POST",
        path,
        payload=payload,
        headers=_campaign_headers(args),
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="mutation")
    )


def cmd_campaign_list(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        "/campaigns",
        query={
            "workspace_id": args.workspace_id,
            "status": args.status,
            "kind": args.kind,
        },
    )
    return (
        error
        if error is not None
        else _emit_campaign_result(args, response, collection="campaigns")
    )


def cmd_campaign_templates(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        "/campaigns/templates",
        query={"workspace_id": args.workspace_id},
    )
    return (
        error
        if error is not None
        else _emit_campaign_result(args, response, collection="templates")
    )


def cmd_campaign_doctor(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        f"/campaigns/templates/{_quoted_identifier(args.template_id)}/doctor",
        query={"workspace_id": args.workspace_id},
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="doctor")
    )


def cmd_campaign_setup_context(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        "/campaigns/setup/context",
        query={"workspace_id": args.workspace_id, "session_id": args.session_id},
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="context")
    )


def cmd_research_prepare(args: argparse.Namespace) -> int:
    """Discover a draft or compile exact pre-registered preparation inputs."""
    compiler_options = (
        "template_id",
        "definition_digest",
        "expected_version",
        "onboarding_id",
        "campaign_id",
        "campaign_title",
        "stop_rules",
        "controller_lease_key_ref",
    )
    if not any(getattr(args, name, None) is not None for name in compiler_options) and not getattr(
        args, "write_inputs", False
    ):
        return cmd_campaign_setup_context(args)
    import sqlite3

    from bashgym.campaigns.autoresearch import AutoResearchStopRules
    from bashgym.campaigns.studio_preparation import (
        PreparationInputsRequired,
        build_registered_preparation,
    )
    from bashgym.config import get_bashgym_dir

    required = (
        "template_id",
        "expected_version",
        "definition_digest",
        "onboarding_id",
        "campaign_id",
        "campaign_title",
        "stop_rules",
        "controller_lease_key_ref",
    )
    missing = [name for name in required if getattr(args, name, None) is None]
    if missing:
        _emit(
            {
                "ok": False,
                "missing_inputs": missing,
                "next_action": "select_missing_inputs",
                "compute_started": False,
            },
            as_json=bool(args.json),
        )
        return 2
    try:
        stop_payload = _read_campaign_json(args.stop_rules, label="stop rules")
        missing = sorted(
            {"max_attempts", "budget_unit", "max_total_cost", "minimum_improvement"}
            - set(stop_payload)
        )
        if missing:
            raise PreparationInputsRequired("stop_rules", "explicit_stop_limits_required")
        from bashgym.studio import read_profile

        profile = read_profile(get_bashgym_dir())
        if profile is not None and (
            args.credential_ref != profile["credential_ref"]
            or _campaign_api_base(args) != profile["api_base"]
        ):
            raise ValueError("studio_preparation_connection_conflict")
        prepared = build_registered_preparation(
            get_bashgym_dir(),
            workspace_id=args.workspace_id,
            template_id=args.template_id,
            expected_definition_digest=args.definition_digest,
            session_id=args.session_id,
            expected_version=args.expected_version,
            onboarding_id=args.onboarding_id,
            campaign_id=args.campaign_id,
            campaign_title=args.campaign_title,
            stop_rules=AutoResearchStopRules.model_validate(stop_payload),
            controller_lease_key_ref=args.controller_lease_key_ref,
        )
        result = prepared.write_inputs() if args.write_inputs else prepared.summary()
        return _emit({"ok": True, **result}, as_json=bool(args.json))
    except PreparationInputsRequired as exc:
        _emit(
            {
                "ok": False,
                "missing_inputs": [{"field": exc.field, "code": exc.code}],
                "next_action": "select_missing_inputs",
                "compute_started": False,
            },
            as_json=bool(args.json),
        )
        return 2
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        candidate = str(exc)
        code = (
            candidate
            if re.fullmatch(r"[a-z][a-z0-9_:]{0,127}", candidate)
            else "preparation_contract_invalid"
        )
        _emit(
            {
                "ok": False,
                "conflicts": [{"code": code}],
                "next_action": "resolve_preparation_conflict",
                "compute_started": False,
            },
            as_json=bool(args.json),
        )
        return 2


def cmd_campaign_setup_step(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "POST",
        "/campaigns/setup/session",
        payload={
            "workspace_id": args.workspace_id,
            "session_id": args.session_id,
            "expected_version": args.expected_version,
            "step": args.step,
            "selection_id": args.selection_id,
        },
        headers={"Idempotency-Key": args.idempotency_key},
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="session")
    )


def _guided_setup_draft(args: argparse.Namespace) -> dict[str, Any]:
    draft = _read_campaign_json(args.draft, label="guided setup draft")
    supplied_workspace = draft.pop("workspace_id", args.workspace_id)
    if supplied_workspace != args.workspace_id:
        raise ValueError("guided setup draft workspace does not match --workspace-id")
    if set(draft) != {"template_id", "installation_id", "bindings", "stop_rules"}:
        raise ValueError("guided setup draft has unsupported fields")
    return {"workspace_id": args.workspace_id, **draft}


def cmd_campaign_setup_doctor(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "POST",
        "/campaigns/setup/doctor",
        payload=_guided_setup_draft(args),
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="doctor")
    )


def cmd_campaign_setup_validate(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "POST",
        "/campaigns/setup/validate",
        payload=_guided_setup_draft(args),
        headers={"Idempotency-Key": args.idempotency_key},
    )
    return (
        error
        if error is not None
        else _emit_campaign_result(args, response, collection="validation")
    )


def cmd_campaign_setup_create(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "POST",
        "/campaigns/setup/create",
        payload={
            "workspace_id": args.workspace_id,
            "campaign_id": args.campaign_id,
            "title": args.title,
            "validation_receipt_id": args.validation_receipt_id,
        },
        headers=_campaign_headers(args),
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="campaign")
    )


def cmd_campaign_inspect_model_artifact(args: argparse.Namespace) -> int:
    """Inspect one explicit local model snapshot without cache discovery or downloads."""

    from bashgym.campaigns.model_onboarding import inspect_model_artifact

    plan = inspect_model_artifact(
        args.artifact_dir,
        model_id=args.model_id,
        model_revision=args.model_revision,
    )
    return _emit(
        {
            "title": "BashGym Model Artifact Inspection",
            "ok": plan.ready_for_binding,
            "model_onboarding_plan": plan.model_dump(mode="json"),
        },
        as_json=bool(args.json),
    )


def cmd_campaign_control_smoke(args: argparse.Namespace) -> int:
    """Run the durable AutoResearch path without a GPU, model, or API key."""

    from tempfile import TemporaryDirectory

    from bashgym.campaigns.control_smoke import run_autoresearch_control_smoke

    try:
        if args.output_dir:
            output_directory = Path(args.output_dir)
            report = run_autoresearch_control_smoke(output_directory)
            report["output_directory"] = str(output_directory.expanduser().resolve())
            report["retained"] = True
        else:
            with TemporaryDirectory(prefix="bashgym-autoresearch-smoke-") as temporary:
                report = run_autoresearch_control_smoke(Path(temporary))
            report["retained"] = False
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    return _emit(
        {"title": "BashGym AutoResearch Control Smoke", **report},
        as_json=bool(args.json),
    )


def cmd_campaign_activate_autoresearch(args: argparse.Namespace) -> int:
    """Bind an installed definition to one registered private SSH model host."""

    import asyncio
    import hashlib

    from bashgym.campaigns import first_party_diagnostic_runner
    from bashgym.campaigns.activation import (
        AutoResearchActivationRequest,
        activate_autoresearch,
    )
    from bashgym.campaigns.autoresearch import load_autoresearch_template_definitions
    from bashgym.campaigns.autoresearch_dataset import AUTORESEARCH_DATASET_RECEIPT_FILENAME
    from bashgym.campaigns.autoresearch_evidence import (
        AUTORESEARCH_EVALUATION_FILENAME,
        validate_evaluator_readiness_contract,
    )
    from bashgym.campaigns.contracts import CodeMutationKind, StageKind
    from bashgym.campaigns.diagnostic_actions import (
        AUTORESEARCH_DIAGNOSTIC_EVIDENCE_FILENAME,
    )
    from bashgym.campaigns.first_party_diagnostic_runner import (
        FIRST_PARTY_DIAGNOSTIC_SOURCE_FILENAME,
        FirstPartyDiagnosticSourceBundle,
        first_party_diagnostic_contract,
    )
    from bashgym.campaigns.installation import autoresearch_binding_plan
    from bashgym.campaigns.lineage import ApprovedSourceRepositoryProfile
    from bashgym.campaigns.remote import (
        ApprovedCodeLineageExecutionBinding,
        ApprovedRemoteExecutorProfile,
        DiagnosticStageContract,
        PinnedRemoteStageProfile,
        RegisteredRemoteEvaluationDatasetSource,
        RegisteredRemoteModelSource,
        RemoteCapacityPolicy,
        RemoteModelArtifactReceipt,
        RemoteTrainingAdapter,
    )
    from bashgym.config import get_bashgym_dir
    from bashgym.device_registry import DeviceRegistry
    from bashgym.gym.remote_trainer import RemoteTrainer, SSHConfig
    from bashgym.ledger.contracts import (
        DatasetSpec,
        DatasetVersionSpec,
        EvaluationSuiteSpec,
        ProjectSpec,
    )

    def sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
        return digest.hexdigest()

    root = Path(args.data_dir).expanduser().resolve() if args.data_dir else get_bashgym_dir()
    install_dir = (
        Path(args.install_dir).expanduser().resolve()
        if args.install_dir
        else root / "campaigns" / "autoresearch-templates"
    )
    definitions = {
        definition.template_id: definition
        for definition in load_autoresearch_template_definitions(install_dir)
    }
    definition = definitions.get(args.template_id)
    if definition is None:
        raise ValueError("installed AutoResearch template was not found")
    binding = autoresearch_binding_plan(definition)
    diagnostic_values = (
        args.diagnostic_script,
        args.diagnostic_contract_file,
        args.diagnostic_budget_reservation,
    )
    first_party_diagnostic = args.first_party_diagnostic_source_bundle
    if first_party_diagnostic and (
        args.diagnostic_script
        or args.diagnostic_contract_file
        or args.diagnostic_input
        or args.diagnostic_arg
    ):
        raise ValueError(
            "the first-party diagnostic bundle cannot be combined with manual diagnostic options"
        )
    if first_party_diagnostic and args.diagnostic_budget_reservation is None:
        raise ValueError(
            "first-party diagnostic activation requires --diagnostic-budget-reservation"
        )
    if (
        not first_party_diagnostic
        and any(value is not None for value in diagnostic_values)
        and not all(value is not None for value in diagnostic_values)
    ):
        raise ValueError(
            "diagnostic activation requires --diagnostic-script, "
            "--diagnostic-contract-file, and --diagnostic-budget-reservation"
        )
    readiness_values = (
        args.evaluator_known_good_case_id,
        args.evaluator_known_bad_case_id,
        args.baseline_repeat_count,
        args.maximum_baseline_spread,
    )
    if any(value is not None for value in readiness_values) and not all(
        value is not None for value in readiness_values
    ):
        raise ValueError("all evaluator readiness options must be supplied together")
    evaluator_readiness_contract = (
        validate_evaluator_readiness_contract(
            {
                "known_good_case_id": args.evaluator_known_good_case_id,
                "known_bad_case_id": args.evaluator_known_bad_case_id,
                "baseline_repeat_count": args.baseline_repeat_count,
                "maximum_baseline_spread": args.maximum_baseline_spread,
            }
        )
        if all(value is not None for value in readiness_values)
        else None
    )
    artifact_receipt = None
    receipt_path = getattr(args, "model_artifact_receipt", None)
    if receipt_path is not None:
        artifact_receipt = RemoteModelArtifactReceipt.model_validate(
            _read_campaign_json(receipt_path, label="model artifact receipt")
        )
        if binding.model_ref != f"hf://{artifact_receipt.model_id}@{artifact_receipt.revision}":
            raise ValueError("activation_model_receipt_identity_mismatch")
    if args.apply and artifact_receipt is None:
        raise ValueError("activation_model_artifact_receipt_required")
    evaluation_outputs = PinnedRemoteStageProfile.confined_outputs(
        tuple(
            sorted(
                {
                    AUTORESEARCH_EVALUATION_FILENAME,
                    *getattr(args, "evaluation_output", []),
                }
            )
        )
    )
    registered_base_model = RegisteredRemoteModelSource(
        schema_version=(
            "campaign_registered_remote_model_source.v2"
            if artifact_receipt is not None
            else "campaign_registered_remote_model_source.v1"
        ),
        source_id=(args.model_source_id or f"{args.executor_profile_id}-registered-base"),
        compute_profile_id=binding.compute_profile_id,
        target_contract_key=binding.target_contract_key,
        model_digest=binding.target_model_digest,
        remote_model_path=args.remote_model_path,
        artifact_receipt=artifact_receipt,
    )
    registered_evaluation_dataset = RegisteredRemoteEvaluationDatasetSource(
        source_id=args.dataset_source_id,
        compute_profile_id=binding.compute_profile_id,
        dataset_version_id=binding.dataset_version_id,
        content_digest=args.dataset_content_digest,
        remote_dataset_path=args.remote_dataset_path,
    )
    evaluator_file = Path(args.evaluator_file).expanduser().resolve()
    training_script = Path(args.training_script).expanduser().resolve()
    training_inputs = tuple(
        sorted(
            {
                *(Path(value).expanduser().resolve() for value in args.training_input),
            },
            key=lambda path: path.name,
        )
    )
    if not training_inputs:
        raise ValueError("--training-input must pin the installation-owned runner config")
    evaluation_inputs = tuple(
        sorted(
            {
                *(Path(value).expanduser().resolve() for value in args.evaluation_input),
            },
            key=lambda path: path.name,
        )
    )

    registry = DeviceRegistry(Path(args.device_registry) if args.device_registry else None)

    async def resolve_and_preflight():
        device = await registry.get_device(args.device_id)
        if device is None:
            raise ValueError("registered compute device was not found")
        if not args.apply:
            return device, None
        result = await RemoteTrainer(
            SSHConfig(
                host=device.host,
                port=device.port,
                username=device.username,
                key_path=device.key_path,
                remote_work_dir=device.work_dir,
            )
        ).preflight_check(require_unsloth=False)
        if not result.ok:
            raise ValueError("registered compute device failed SSH preflight")
        adapter = RemoteTrainingAdapter(
            SSHConfig(
                host=device.host,
                port=device.port,
                username=device.username,
                key_path=device.key_path,
                remote_work_dir=device.work_dir,
            ),
            compute_profile_id=binding.compute_profile_id,
        )
        await adapter.verify_registered_base_model(registered_base_model)
        await adapter.verify_registered_evaluation_dataset(registered_evaluation_dataset)
        await registry.update_capabilities(device.id, result.capabilities())
        return device, result

    device, preflight = asyncio.run(resolve_and_preflight())
    source_repository = Path(args.source_repository).expanduser().resolve()
    mutation_paths: dict[CodeMutationKind, list[str]] = {}
    for raw in args.mutation_path:
        kind_raw, separator, relative_path = raw.partition("=")
        if not separator:
            raise ValueError("--mutation-path must use KIND=repository/relative/path")
        kind = CodeMutationKind(kind_raw)
        mutation_paths.setdefault(kind, []).append(relative_path)
    source_profile = ApprovedSourceRepositoryProfile(
        profile_id=binding.source_repository_profile_id,
        repository_path=source_repository,
        allowed_mutation_paths={
            kind: tuple(sorted(set(paths))) for kind, paths in mutation_paths.items()
        },
    )
    input_hashes = {path.name: sha256_file(path) for path in training_inputs}
    evaluation_input_hashes = {path.name: sha256_file(path) for path in evaluation_inputs}
    capacity = RemoteCapacityPolicy(
        minimum_available_memory_gib=args.minimum_available_memory_gib,
        minimum_available_disk_gib=args.minimum_available_disk_gib,
        maximum_external_gpu_processes=args.maximum_external_gpu_processes,
    )
    training_stage_kinds = [StageKind.FULL_TRAINING]
    if args.smoke_budget_reservation is not None:
        training_stage_kinds.append(StageKind.SMOKE_TRAINING)
    reservations = {StageKind.FULL_TRAINING: args.full_budget_reservation}
    if args.smoke_budget_reservation is not None:
        reservations[StageKind.SMOKE_TRAINING] = args.smoke_budget_reservation
    training_stages = tuple(
        PinnedRemoteStageProfile(
            stage=stage,
            script_path=training_script,
            script_sha256=sha256_file(training_script),
            input_files=training_inputs,
            input_sha256=input_hashes,
            script_args=tuple(args.training_arg),
            output_paths=(
                (
                    "checkpoints",
                    "final",
                    "training_manifest.json",
                    "training_metrics.jsonl",
                )
                if stage == StageKind.FULL_TRAINING and args.intermediate_checkpoint_limit > 0
                else (
                    "final",
                    "training_manifest.json",
                    "training_metrics.jsonl",
                )
            ),
            capacity_policy=capacity,
            budget_unit=definition.policy.stop_rules.budget_unit,  # type: ignore[union-attr]
            budget_reservation=reservations[stage],
            python_executable=args.python_executable,
            code_lineage_binding=ApprovedCodeLineageExecutionBinding(
                binding_id=f"{args.executor_profile_id}-{stage.value}-source-v1",
                binding_revision=1,
                source_repository_profile_id=source_profile.profile_id,
                entrypoint_path=args.source_entrypoint,
            ),
        )
        for stage in training_stage_kinds
    )
    evaluation_stage = PinnedRemoteStageProfile(
        stage=StageKind.DEVELOPMENT_EVALUATION,
        script_path=evaluator_file,
        script_sha256=sha256_file(evaluator_file),
        input_files=evaluation_inputs,
        input_sha256=evaluation_input_hashes,
        script_args=(
            *tuple(args.evaluation_arg),
            *(
                ("--checkpoint-limit", str(args.intermediate_checkpoint_limit))
                if args.intermediate_checkpoint_limit > 0
                else ()
            ),
        ),
        output_paths=evaluation_outputs,
        capacity_policy=capacity,
        budget_unit=definition.policy.stop_rules.budget_unit,  # type: ignore[union-attr]
        budget_reservation=args.evaluation_budget_reservation,
        python_executable=args.python_executable,
    )
    diagnostic_stage = None
    if first_party_diagnostic:
        source_bundle = Path(first_party_diagnostic).expanduser().resolve()
        if source_bundle.name != FIRST_PARTY_DIAGNOSTIC_SOURCE_FILENAME:
            raise ValueError(
                "the first-party diagnostic source bundle must be named "
                f"{FIRST_PARTY_DIAGNOSTIC_SOURCE_FILENAME}"
            )
        FirstPartyDiagnosticSourceBundle.from_file(source_bundle)
        diagnostic_script = Path(first_party_diagnostic_runner.__file__).resolve()
        diagnostic_contract = first_party_diagnostic_contract()
        diagnostic_inputs = (source_bundle,)
        diagnostic_args: tuple[str, ...] = ()
    elif all(value is not None for value in diagnostic_values):
        diagnostic_script = Path(args.diagnostic_script).expanduser().resolve()
        diagnostic_contract_path = Path(args.diagnostic_contract_file).expanduser().resolve()
        diagnostic_contract = DiagnosticStageContract.model_validate_json(
            diagnostic_contract_path.read_text(encoding="utf-8")
        )
        diagnostic_inputs = tuple(
            sorted(
                {Path(value).expanduser().resolve() for value in args.diagnostic_input},
                key=lambda path: path.name,
            )
        )
        diagnostic_args = tuple(args.diagnostic_arg)
    else:
        diagnostic_script = None
        diagnostic_contract = None
        diagnostic_inputs = ()
        diagnostic_args = ()
    if diagnostic_script is not None and diagnostic_contract is not None:
        diagnostic_stage = PinnedRemoteStageProfile(
            stage=StageKind.CONTRACT_EVALUATION,
            script_path=diagnostic_script,
            script_sha256=sha256_file(diagnostic_script),
            input_files=diagnostic_inputs,
            input_sha256={path.name: sha256_file(path) for path in diagnostic_inputs},
            script_args=diagnostic_args,
            output_paths=(AUTORESEARCH_DIAGNOSTIC_EVIDENCE_FILENAME,),
            capacity_policy=capacity,
            budget_unit=definition.policy.stop_rules.budget_unit,  # type: ignore[union-attr]
            budget_reservation=args.diagnostic_budget_reservation,
            python_executable=args.python_executable,
            diagnostic_contract=diagnostic_contract,
        )
    data_build_stage = None
    data_build_requested = bool(
        args.data_build_script
        or args.data_build_input
        or args.data_build_arg
        or args.data_build_budget_reservation is not None
    )
    if data_build_requested:
        if (
            not args.data_build_script
            or not args.data_build_input
            or args.data_build_budget_reservation is None
        ):
            raise ValueError(
                "Data Designer activation requires --data-build-script, "
                "--data-build-input, and --data-build-budget-reservation"
            )
        data_build_script = Path(args.data_build_script).expanduser().resolve()
        data_build_inputs = tuple(
            sorted(
                {Path(value).expanduser().resolve() for value in args.data_build_input},
                key=lambda path: path.name,
            )
        )
        data_build_stage = PinnedRemoteStageProfile(
            stage=StageKind.DATA_BUILD,
            script_path=data_build_script,
            script_sha256=sha256_file(data_build_script),
            input_files=data_build_inputs,
            input_sha256={path.name: sha256_file(path) for path in data_build_inputs},
            script_args=tuple(args.data_build_arg),
            output_paths=(AUTORESEARCH_DATASET_RECEIPT_FILENAME, "dataset"),
            capacity_policy=capacity,
            budget_unit=definition.policy.stop_rules.budget_unit,  # type: ignore[union-attr]
            budget_reservation=args.data_build_budget_reservation,
            python_executable=args.python_executable,
            code_lineage_binding=ApprovedCodeLineageExecutionBinding(
                binding_id=f"{args.executor_profile_id}-data-build-source-v1",
                binding_revision=1,
                source_repository_profile_id=source_profile.profile_id,
                entrypoint_path=args.source_entrypoint,
            ),
        )
    executor = ApprovedRemoteExecutorProfile(
        profile_id=args.executor_profile_id,
        profile_revision=args.executor_profile_revision,
        compute_profile_id=binding.compute_profile_id,
        target_contract_key=binding.target_contract_key,
        target_model_digest=binding.target_model_digest,
        host=device.host,
        username=device.username,
        port=device.port,
        key_path=device.key_path,
        remote_work_dir=device.work_dir,
        stages=tuple(
            stage
            for stage in (
                data_build_stage,
                diagnostic_stage,
                evaluation_stage,
                *training_stages,
            )
            if stage is not None
        ),
        registered_base_model=registered_base_model,
        registered_evaluation_dataset=registered_evaluation_dataset,
    )
    task_type = definition.target_model.task
    request = AutoResearchActivationRequest(
        workspace_id=args.workspace_id,
        project=ProjectSpec(
            workspace_id=args.workspace_id,
            project_id=binding.ledger_project_id,
            display_name=args.project_name,
            description=args.project_description,
            owner_actor_id=args.owner_actor_id,
            tags=tuple(sorted(set(args.project_tag))),
        ),
        dataset=DatasetSpec(
            workspace_id=args.workspace_id,
            project_id=binding.ledger_project_id,
            dataset_id=args.dataset_id,
            display_name=args.dataset_name,
            task_type=task_type,
        ),
        dataset_version=DatasetVersionSpec(
            workspace_id=args.workspace_id,
            project_id=binding.ledger_project_id,
            dataset_id=args.dataset_id,
            dataset_version_id=binding.dataset_version_id,
            source_uri=registered_evaluation_dataset.source_uri,
            content_digest=registered_evaluation_dataset.content_digest,
        ),
        evaluation_suite=EvaluationSuiteSpec(
            workspace_id=args.workspace_id,
            project_id=binding.ledger_project_id,
            evaluation_suite_id=binding.evaluation_suite_id,
            name=args.evaluation_name,
            task_type=task_type,
            dataset_version_id=binding.dataset_version_id,
            metric_contract={
                "primary_metric": binding.primary_metric,
                "metric_direction": binding.metric_direction.value,
                **(
                    {"evaluator_readiness": evaluator_readiness_contract}
                    if evaluator_readiness_contract is not None
                    else {}
                ),
            },
            code_digest=sha256_file(evaluator_file),
        ),
        source_profile=source_profile,
        executor_profile=executor,
    )
    receipt = activate_autoresearch(
        definition,
        request,
        data_directory=root,
        apply=bool(args.apply),
        install_service=bool(args.install_worker),
    )
    return _emit(
        {
            "title": "BashGym AutoResearch Activation",
            "ok": bool(receipt.doctor.materializable) if receipt.doctor else True,
            "activation": receipt.model_dump(mode="json"),
            "compute_preflight": (
                {
                    "device_id": device.id,
                    "status": "not_run",
                    "reason": "plan_mode",
                }
                if preflight is None
                else {
                    "device_id": device.id,
                    "status": "passed",
                    "ok": preflight.ok,
                    "effective_vram_gb": preflight.effective_vram_gb,
                    "unified_memory": preflight.unified_memory,
                    "disk_free_gb": preflight.disk_free_gb,
                    "gpu_count": len(preflight.gpus or []),
                    "warnings": preflight.warnings,
                }
            ),
            "next": (
                "Re-run with --apply after reviewing this plan."
                if not args.apply
                else (
                    "The resident worker is online and the template is launch-ready."
                    if receipt.doctor and receipt.doctor.launch_ready
                    else "Install/start the resident worker, then run campaign doctor."
                )
            ),
        },
        as_json=bool(args.json),
    )


def cmd_campaign_sync_autoresearch_registry(args: argparse.Namespace) -> int:
    """Plan or atomically apply logical setup bindings from activation evidence."""

    from bashgym.campaigns.autoresearch import load_autoresearch_template_definitions
    from bashgym.campaigns.registry_sync import (
        MAX_REGISTRY_SYNC_DEFINITIONS,
        apply_autoresearch_registry_sync,
        plan_autoresearch_registry_sync,
        resolve_autoresearch_installation_id,
    )
    from bashgym.campaigns.worker_service import read_worker_config
    from bashgym.config import get_bashgym_dir
    from bashgym.ledger.persistence import ExperimentLedgerRepository

    root = Path(args.data_dir).expanduser().resolve() if args.data_dir else get_bashgym_dir()
    install_dir = (
        Path(args.install_dir).expanduser().resolve()
        if args.install_dir
        else root / "campaigns" / "autoresearch-templates"
    )
    worker_config_path = (
        Path(args.worker_config).expanduser().resolve()
        if args.worker_config
        else root / "campaigns" / "worker-config.v1.json"
    )
    database_path = root / "campaigns" / "campaigns.sqlite3"
    if not worker_config_path.is_file():
        raise ValueError("activation_worker_config_unavailable: run activate-autoresearch --apply")
    if not database_path.is_file():
        raise ValueError("activation_ledger_unavailable: run activate-autoresearch --apply")
    definition_files = 0
    directory_entries = 0
    if install_dir.is_dir():
        with os.scandir(install_dir) as entries:
            for entry in entries:
                directory_entries += 1
                if directory_entries > MAX_REGISTRY_SYNC_DEFINITIONS * 4:
                    raise ValueError("installed_definition_directory_limit_exceeded")
                if entry.name.endswith(".json"):
                    definition_files += 1
                    if definition_files > MAX_REGISTRY_SYNC_DEFINITIONS:
                        raise ValueError("installed_definitions_limit_exceeded")
    definitions = load_autoresearch_template_definitions(install_dir)
    if args.template_ids:
        requested = set(args.template_ids)
        definitions = tuple(item for item in definitions if item.template_id in requested)
        if requested != {item.template_id for item in definitions}:
            raise ValueError("installed_autoresearch_template_not_found")
    installation_id = resolve_autoresearch_installation_id(
        args.installation_id,
        apply=bool(args.apply),
    )
    plan = plan_autoresearch_registry_sync(
        definitions=definitions,
        workspace_id=args.workspace_id,
        installation_id=installation_id,
        ledger=ExperimentLedgerRepository.open_existing(database_path),
        worker_config=read_worker_config(worker_config_path),
    )
    payload: dict[str, Any] = {
        "title": "BashGym AutoResearch Registry Sync",
        "mode": "plan",
        "plan": plan.model_dump(mode="json"),
    }
    if args.apply:
        if not args.controller_owner_id or not args.controller_lease_key_ref:
            raise ValueError("registry_apply_authority_incomplete")
        from bashgym.secrets import get_secret

        lease_key = get_secret(args.controller_lease_key_ref)
        if not lease_key:
            raise ValueError("registry_apply_lease_authority_unavailable")
        receipt = apply_autoresearch_registry_sync(
            plan,
            database_path=database_path,
            controller_owner_id=args.controller_owner_id,
            controller_lease_key=lease_key,
        )
        payload["mode"] = "apply"
        payload["receipt"] = receipt.model_dump(mode="json")
    return _emit(payload, as_json=bool(args.json))


_CAMPAIGN_LOCAL_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$")


def cmd_campaign_capture_script(args: argparse.Namespace) -> int:
    """Recover the exact bytes of an existing approved launcher."""
    from bashgym.campaigns.contracts import StageKind
    from bashgym.campaigns.registered_materials import capture_registered_script
    from bashgym.config import get_bashgym_dir

    receipt = capture_registered_script(
        get_bashgym_dir() / "campaigns" / "worker-config.v1.json",
        args.profile_id,
        StageKind(args.stage),
        Path(args.source),
    )
    return _emit({"ok": True, **receipt}, as_json=bool(args.json))


def cmd_campaign_provision_local_operator(args: argparse.Namespace) -> int:
    """Provision one local human credential without exposing its raw token."""

    from bashgym import secrets as secret_store
    from bashgym.campaigns.auth import CampaignAuthService
    from bashgym.campaigns.autoresearch import AutoResearchRepository
    from bashgym.campaigns.contracts import AutonomyProfile
    from bashgym.config import get_bashgym_dir
    from bashgym.mcp.policy import validate_secret_ref_name

    workspace_id = args.workspace_id
    actor_id = args.actor_id
    credential_ref = args.credential_ref
    if not _CAMPAIGN_LOCAL_IDENTIFIER_RE.fullmatch(workspace_id):
        raise ValueError("workspace ID must be a bounded campaign identifier")
    if not _CAMPAIGN_LOCAL_IDENTIFIER_RE.fullmatch(actor_id):
        raise ValueError("actor ID must be a bounded campaign identifier")
    validate_secret_ref_name(credential_ref)
    if not 1 <= args.ttl_days <= 90:
        raise ValueError("operator credential TTL must be between 1 and 90 days")
    if secret_store.get_secret(credential_ref) is not None:
        raise ValueError("campaign credential reference is already configured")

    root = Path(args.data_dir).expanduser().resolve() if args.data_dir else get_bashgym_dir()
    repository = AutoResearchRepository(root / "campaigns" / "campaigns.sqlite3")
    repository.initialize()
    auth = CampaignAuthService(repository)
    issued = auth.issue_refresh_credential(
        actor_id=actor_id,
        autonomy_profile=AutonomyProfile.DESKTOP_USER,
        workspace_ids=(workspace_id,),
        ttl=timedelta(days=args.ttl_days),
    )
    try:
        secret_store.set_secret(credential_ref, issued.raw_token)
    except Exception:
        try:
            auth.revoke_credential(
                issued.credential_id,
                reason="local_operator_secret_storage_failed",
            )
        except Exception:
            raise ValueError(
                "campaign credential storage failed and the issued credential could not be revoked"
            ) from None
        raise ValueError(
            "campaign credential storage failed; issued credential was revoked"
        ) from None

    return _emit(
        {
            "title": "BashGym Local Campaign Operator Provisioned",
            "ok": True,
            "credential_id": issued.credential_id,
            "credential_ref": credential_ref,
            "actor_id": actor_id,
            "autonomy_profile": AutonomyProfile.DESKTOP_USER.value,
            "workspace_id": workspace_id,
            "expires_at": issued.expires_at.isoformat(),
            "next": [
                {
                    "reason": "Verify authenticated campaign access.",
                    "command": (
                        f"bashgym campaign list --workspace-id {workspace_id} "
                        f"--credential-ref {credential_ref} --json"
                    ),
                }
            ],
        },
        as_json=bool(args.json),
    )


def cmd_campaign_setup_autoresearch(args: argparse.Namespace) -> int:
    """Build and install one explicit quality-campaign definition locally."""

    from bashgym.campaigns.installation import (
        build_quality_autoresearch_definition,
        install_autoresearch_definition,
    )
    from bashgym.config import get_bashgym_dir

    deadline = None
    if args.deadline:
        try:
            deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("deadline must be an ISO-8601 datetime") from exc
        if deadline.tzinfo is None:
            raise ValueError("deadline must include a timezone")
    model_onboarding_plan = None
    if args.model_artifact_dir:
        from bashgym.campaigns.model_onboarding import inspect_model_artifact

        if not args.model_ref.startswith("hf://") or "@" not in args.model_ref:
            raise ValueError(
                "--model-artifact-dir requires --model-ref in hf://organization/repository@revision format"
            )
        model_id, model_revision = args.model_ref.removeprefix("hf://").rsplit("@", 1)
        model_onboarding_plan = inspect_model_artifact(
            args.model_artifact_dir,
            model_id=model_id,
            model_revision=model_revision,
        )
        if model_onboarding_plan.model_ref != args.model_ref:
            raise ValueError("inspected artifact identity does not match --model-ref")
        if model_onboarding_plan.task != args.task:
            raise ValueError("inspected artifact task does not match --task")
        if not model_onboarding_plan.ready_for_binding:
            raise ValueError("inspected artifact is not a training-ready base model")

    definition = build_quality_autoresearch_definition(
        template_id=args.template_id,
        template_revision=args.template_revision,
        objective=args.objective,
        model_ref=args.model_ref,
        target_contract_key=args.target_contract_key,
        task=args.task,
        dataset_version_id=args.dataset_version_id,
        compute_profile_id=args.compute_profile_id,
        source_repository_profile_id=args.source_repository_profile_id,
        ledger_project_id=args.ledger_project_id,
        evaluation_suite_id=args.evaluation_suite_id,
        primary_metric=args.primary_metric,
        metric_direction=args.metric_direction,
        budget_unit=args.budget_unit,
        budget_limit=args.budget_limit,
        max_attempts=args.max_attempts,
        minimum_improvement=args.minimum_improvement,
        target_metric=args.target_metric,
        deadline=deadline,
        retention_days_failed=args.retention_days_failed,
    )
    directory = (
        Path(args.install_dir)
        if args.install_dir
        else get_bashgym_dir() / "campaigns" / "autoresearch-templates"
    )
    receipt = install_autoresearch_definition(
        definition,
        directory=directory,
        replace=args.replace,
    )
    payload = {
        "title": "BashGym AutoResearch Installation",
        "ok": True,
        **receipt.model_dump(mode="json"),
        "next": [
            {
                "reason": "Register the exact ledger and private-compute bindings shown above.",
                "command": "bashgym campaign doctor --template "
                f"{definition.template_id} --workspace-id <workspace> "
                "--credential-ref <refresh-secret-ref> --json",
            }
        ],
    }
    if model_onboarding_plan is not None:
        payload["model_onboarding_plan"] = model_onboarding_plan.model_dump(mode="json")
    return _emit(payload, as_json=bool(args.json))


def cmd_campaign_setup_nemo_rl(args: argparse.Namespace) -> int:
    """Install one exact NeMo RL backend into a registered compute profile."""

    import asyncio

    from bashgym.campaigns.contracts import StageKind
    from bashgym.campaigns.nemo_rl import (
        ApprovedNemoGymBinding,
        ApprovedNemoRLProfile,
        NemoRLExecutionMode,
        NemoRLInstallationReceipt,
        NemoRLModelSupportLevel,
        NemoRLStageBinding,
        sha256_file,
    )
    from bashgym.campaigns.nemo_rl_installation import bind_nemo_rl_profile
    from bashgym.campaigns.remote import RemoteTrainingAdapter
    from bashgym.campaigns.worker_service import (
        WorkerRunConfig,
        read_worker_config,
        write_worker_config,
    )
    from bashgym.config import get_bashgym_dir
    from bashgym.environments.nemo_gym import inspect_nemo_gym_bundle_archive
    from bashgym.gym.remote_trainer import SSHConfig

    worker_config_path = (
        Path(args.worker_config).expanduser().resolve()
        if args.worker_config
        else get_bashgym_dir() / "campaigns" / "worker-config.v1.json"
    )
    config = read_worker_config(worker_config_path)
    matches = [
        profile
        for profile in config.approved_remote_profiles
        if profile.profile_id == args.executor_profile_id
    ]
    if len(matches) != 1:
        raise ValueError("executor profile must resolve exactly once in the worker config")
    executor = matches[0]
    if executor.nemo_rl is None and not args.allow_training_stage_replacement:
        raise ValueError(
            "initial NeMo RL setup replaces smoke/full training stages; "
            "select a dedicated executor profile and pass "
            "--allow-training-stage-replacement"
        )
    image_digest = args.image_reference.rpartition("@sha256:")[2]
    dataset = Path(args.dataset).expanduser().resolve()
    nemo_gym = None
    if args.nemo_gym_bundle:
        bundle_archive = Path(args.nemo_gym_bundle).expanduser().resolve()
        bundle_manifest = inspect_nemo_gym_bundle_archive(bundle_archive)
        resources_config = args.nemo_gym_resources_config
        if resources_config is None:
            prefix = f"resources_servers/{bundle_manifest['resources_server_id']}/configs/"
            candidates = tuple(
                item["path"]
                for item in bundle_manifest["files"]
                if str(item["path"]).startswith(prefix)
                and str(item["path"]).endswith((".yaml", ".yml"))
            )
            if len(candidates) != 1:
                raise ValueError(
                    "NeMo Gym bundle resources config must resolve exactly once; "
                    "pass --nemo-gym-resources-config"
                )
            resources_config = candidates[0]
        nemo_gym = ApprovedNemoGymBinding(
            bundle_archive_path=bundle_archive,
            bundle_archive_sha256=sha256_file(bundle_archive),
            bundle_digest=bundle_manifest["bundle_digest"],
            nemo_gym_source_revision=bundle_manifest["nemo_gym_source_revision"],
            environment_id=bundle_manifest["environment_id"],
            environment_digest=bundle_manifest["environment_digest"],
            resources_server_id=bundle_manifest["resources_server_id"],
            resources_config_path=resources_config,
        )
    elif args.nemo_gym_resources_config:
        raise ValueError("--nemo-gym-resources-config requires --nemo-gym-bundle")
    entrypoint = args.entrypoint or (
        "examples/nemo_gym/run_grpo_nemo_gym.py" if nemo_gym is not None else "examples/run_grpo.py"
    )
    provisional = ApprovedNemoRLProfile(
        profile_id=args.nemo_profile_id,
        profile_revision=args.profile_revision,
        compute_profile_id=executor.compute_profile_id,
        target_contract_key=executor.target_contract_key,
        target_model_digest=executor.target_model_digest,
        release=args.release,
        source_revision=args.source_revision,
        image_reference=args.image_reference,
        image_digest=image_digest,
        platform=args.platform,
        model_id=args.model_id,
        model_revision=args.model_revision,
        remote_model_path=args.remote_model_path,
        model_support_level=NemoRLModelSupportLevel(args.model_support_level),
        entrypoint_path=entrypoint,
        recipe_path=args.recipe,
        recipe_sha256=args.recipe_sha256,
        dataset_path=dataset,
        dataset_sha256=sha256_file(dataset),
        verifier_id=args.verifier_id,
        verifier_digest=args.verifier_digest,
        stage_bindings=(
            NemoRLStageBinding(
                stage=StageKind.FULL_TRAINING,
                mode=NemoRLExecutionMode.GRPO,
                max_steps=args.max_steps,
                learning_rate=args.learning_rate,
            ),
            NemoRLStageBinding(
                stage=StageKind.SMOKE_TRAINING,
                mode=NemoRLExecutionMode.NO_UPDATE,
                max_steps=1,
                learning_rate=0,
            ),
        ),
        gpu_count=args.gpu_count,
        shared_memory_gib=args.shared_memory_gib,
        minimum_available_disk_gib=args.minimum_available_disk_gib,
        overrides=tuple(sorted(args.override or ())),
        nemo_gym=nemo_gym,
    )
    adapter = RemoteTrainingAdapter(
        SSHConfig(
            host=executor.host,
            username=executor.username,
            port=executor.port,
            key_path=executor.key_path,
            remote_work_dir=executor.remote_work_dir,
        ),
        compute_profile_id=executor.compute_profile_id,
    )
    runtime_receipt = asyncio.run(
        adapter.nemo_rl_preflight(provisional, pull_image=bool(args.pull_image))
    )
    runtime_ready = bool(
        runtime_receipt.docker_ready
        and runtime_receipt.nvidia_runtime_ready
        and runtime_receipt.image_ready
        and runtime_receipt.source_ready
        and runtime_receipt.recipe_ready
        and runtime_receipt.model_ready
        and runtime_receipt.platform == provisional.platform
        and runtime_receipt.gpu_count >= provisional.gpu_count
        and runtime_receipt.available_disk_gib >= provisional.minimum_available_disk_gib
        and runtime_receipt.shared_memory_gib >= provisional.shared_memory_gib
        and (provisional.nemo_gym is None or runtime_receipt.nemo_gym_source_ready is True)
    )
    if not runtime_ready:
        raise RuntimeError("nemo_rl_runtime_not_ready")
    profile_payload = provisional.model_dump(
        mode="python",
        exclude={"profile_digest", "runtime_receipt"},
    )
    nemo_profile = ApprovedNemoRLProfile.model_validate(
        {**profile_payload, "runtime_receipt": runtime_receipt}
    )
    revised = bind_nemo_rl_profile(
        executor,
        nemo_profile,
        replace=bool(args.replace),
        allow_training_stage_replacement=bool(args.allow_training_stage_replacement),
    )
    remote_profiles = tuple(
        sorted(
            (
                revised if profile.profile_id == executor.profile_id else profile
                for profile in config.approved_remote_profiles
            ),
            key=lambda profile: (
                profile.compute_profile_id,
                profile.target_contract_key,
                profile.profile_id,
                profile.profile_revision,
            ),
        )
    )
    config_payload = config.model_dump(mode="python")
    config_payload["approved_remote_profiles"] = remote_profiles
    write_worker_config(worker_config_path, WorkerRunConfig.model_validate(config_payload))
    receipt = NemoRLInstallationReceipt(
        worker_config_path=str(worker_config_path),
        executor_profile_id=executor.profile_id,
        nemo_profile_id=nemo_profile.profile_id,
        nemo_profile_digest=nemo_profile.profile_digest,
        runtime_receipt=runtime_receipt,
        replaced=executor.nemo_rl is not None,
    )
    return _emit(
        {
            "title": "BashGym NeMo RL Installation",
            "ok": True,
            **receipt.model_dump(mode="json"),
            "restart_required": True,
        },
        as_json=bool(args.json),
    )


def cmd_campaign_status(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        f"/campaigns/{_quoted_identifier(args.campaign_id)}",
        query={"workspace_id": args.workspace_id},
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="status")
    )


def cmd_campaign_autoresearch(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "autoresearch", "autoresearch")


def cmd_campaign_control_room(args: argparse.Namespace) -> int:
    return _campaign_read_collection(
        args,
        "control-room-snapshot",
        "control-room",
    )


def cmd_research_state(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "research-state", "research")


def cmd_research_failures(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "research-failures", "failures")


def cmd_research_context(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "POST",
        "/research/context",
        payload={
            "workspace_id": args.workspace_id,
            "campaign_id": args.campaign_id,
            "proposal_id": args.proposal_id,
            "query": args.query,
            "categories": args.categories.split(","),
            "limit": args.limit,
        },
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="context")
    )


def cmd_research_wait(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/research-wait",
        query={
            "workspace_id": args.workspace_id,
            "after_cursor": args.after_cursor,
            "timeout_seconds": args.timeout_seconds,
        },
        timeout=args.timeout_seconds + 5,
    )
    return error if error is not None else _emit_campaign_result(args, response, collection="wait")


def cmd_studio_init(args: argparse.Namespace) -> int:
    from bashgym.config import get_bashgym_dir
    from bashgym.studio import initialize

    try:
        result = initialize(
            get_bashgym_dir(),
            workspace_id=args.workspace_id,
            agent_host=args.agent_host,
            api_port=args.api_port,
            start_service=not args.no_service,
        )
        return _emit(result, as_json=bool(args.json))
    except Exception as exc:
        return _local_runtime_error(args, exc)


def cmd_studio_doctor(args: argparse.Namespace) -> int:
    from bashgym.config import get_bashgym_dir
    from bashgym.studio import doctor

    try:
        return _emit(doctor(get_bashgym_dir()), as_json=bool(args.json))
    except Exception as exc:
        return _local_runtime_error(args, exc)


def cmd_training_compare_recipes(args: argparse.Namespace) -> int:
    from bashgym.gym.recipe_comparison import compare_recipe_run_files

    try:
        result = compare_recipe_run_files(args.baseline, args.candidate)
        return _emit(result, as_json=bool(args.json))
    except (ValueError, OSError) as exc:
        return _local_runtime_error(args, exc)


def cmd_coding_environments(args: argparse.Namespace) -> int:
    from bashgym.environments.personal_coding import (
        build_personal_coding_bundle,
        load_personal_coding_bundle,
    )

    try:
        if args.environments_command == "build-coding":
            result = build_personal_coding_bundle(args.output)
        elif args.environments_command == "inspect-coding":
            specs = load_personal_coding_bundle(args.dataset, split=args.split)
            result = {
                "schema_version": "bashgym.coding_inspection.v1",
                "valid": True,
                "tasks": [
                    {
                        "id": item.id,
                        "split": item.metadata["split"],
                        "content_sha256": item.metadata["content_sha256"],
                    }
                    for item in specs
                ],
                "provenance": "authored_synthetic",
            }
        else:
            from bashgym.environments.nemo_gym import create_nemo_gym_bundle_archive
            from bashgym.environments.personal_coding_nemo import (
                export_personal_coding_nemo_gym_bundle,
            )

            if args.archive and Path(args.archive).exists():
                raise FileExistsError("Archive destination already exists")
            result = export_personal_coding_nemo_gym_bundle(
                args.dataset,
                args.output,
                nemo_gym_revision=args.nemo_gym_revision,
                bashgym_revision=args.bashgym_revision,
                sandbox_image=args.sandbox_image,
            )
            if args.archive:
                result = {
                    **result,
                    "archive": create_nemo_gym_bundle_archive(args.output, args.archive),
                }
        return _emit({**result, "compute_started": False}, as_json=bool(args.json))
    except (ValueError, OSError) as exc:
        return _local_runtime_error(args, exc)


def cmd_research_onboard(args: argparse.Namespace) -> int:
    """Plan or apply one deterministic AutoResearch preparation contract."""

    from bashgym.campaigns.onboarding import (
        AutoResearchOnboardingContract,
        AutoResearchOnboardingCoordinator,
        build_local_onboarding_services,
    )

    contract = AutoResearchOnboardingContract.from_file(Path(args.contract))
    if not args.apply:
        onboarding = AutoResearchOnboardingCoordinator.plan(contract)
        mode = "plan"
    else:
        onboarding = AutoResearchOnboardingCoordinator(
            build_local_onboarding_services(contract)
        ).apply(contract)
        mode = "apply"
    return _emit(
        {
            "title": "BashGym AutoResearch Onboarding",
            "ok": True,
            "mode": mode,
            "onboarding": onboarding.model_dump(mode="json"),
        },
        as_json=bool(args.json),
    )


def cmd_service_status(args: argparse.Namespace) -> int:
    """Read resident API and worker liveness without requiring the UI or API."""

    from bashgym.campaigns.worker_service import (
        ApiServiceManager,
        WorkerServiceManager,
        build_api_service_definition,
        build_service_definition,
        probe_api_health,
        project_controller_status_from_database,
        read_worker_config,
    )
    from bashgym.config import get_bashgym_dir

    root = get_bashgym_dir().resolve()
    api = ApiServiceManager().status(build_api_service_definition(data_directory=root))
    api_health = probe_api_health(expected_state_root=root)
    api = {**api, "health": api_health}
    config_path = root / "campaigns" / "worker-config.v1.json"
    worker_ready = False
    if config_path.is_file():
        config = read_worker_config(config_path)
        controller = project_controller_status_from_database(config.database_path, root)
        worker = WorkerServiceManager().status(
            build_service_definition(config_path),
            controller,
        )
        worker_ready = bool(
            config.controller_owner_id is not None
            and controller.online
            and controller.owner_id == config.controller_owner_id
        )
    else:
        worker = {
            "schema_version": "campaign_worker_service_status.v1",
            "installed": False,
            "supervisor_state": "unavailable",
            "controller": {"online": False, "state": "offline"},
        }
    ready = (
        api["installed"]
        and api["supervisor_state"] == "available"
        and api_health["healthy"]
        and api_health["state_root_match"]
        and worker_ready
    )
    return _emit(
        {
            "title": "BashGym Resident Services",
            "ok": True,
            "ready": ready,
            "api": api,
            "worker": worker,
        },
        as_json=bool(args.json),
    )


def _campaign_read_collection(args: argparse.Namespace, suffix: str, collection: str) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/{suffix}",
        query={"workspace_id": args.workspace_id},
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection=collection)
    )


def cmd_campaign_manifest(args: argparse.Namespace) -> int:
    return _campaign_read_collection(
        args,
        f"manifest/{args.revision}",
        "manifest",
    )


def cmd_campaign_evidence(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "evidence", "evidence")


def cmd_campaign_ledger(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "ledger", "ledger")


def cmd_campaign_artifacts(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "artifacts", "artifacts")


def cmd_campaign_proposals(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "proposals", "proposals")


def cmd_campaign_studies(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "studies", "studies")


def cmd_campaign_study(args: argparse.Namespace) -> int:
    return _campaign_read_collection(
        args,
        f"studies/{_quoted_identifier(args.study_id)}",
        "study",
    )


def _parse_set_changes(values: list[str] | None) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    for item in values or ():
        key, separator, raw = item.partition("=")
        if not separator or not key.strip():
            raise ValueError("--set expects KEY=JSON")
        changes[key.strip()] = json.loads(raw)
    return changes


def cmd_research_clone_study(args: argparse.Namespace) -> int:
    try:
        changes = _parse_set_changes(args.set_changes)
        if args.changes_path:
            changes = {
                **_read_campaign_json(args.changes_path, label="clone changes"),
                **changes,
            }
    except ValueError as exc:
        return _campaign_error(args, exc)
    response, error = _campaign_request(
        args,
        "POST",
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/studies/"
        f"{_quoted_identifier(args.study_id)}/clone",
        payload={
            "workspace_id": args.workspace_id,
            "proposal_id": args.proposal_id,
            "changes": changes,
        },
    )
    if error is not None:
        return error
    if args.output and isinstance(response, dict) and isinstance(response.get("submission"), dict):
        try:
            Path(args.output).write_text(
                json.dumps(response["submission"], indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError as exc:
            return _campaign_error(
                args, ValueError(f"could not write the clone submission to {args.output}: {exc}")
            )
    return _emit_campaign_result(args, response, collection="clone")


def cmd_campaign_attempts(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "attempts", "attempts")


def cmd_campaign_comparisons(args: argparse.Namespace) -> int:
    return _campaign_read_collection(args, "comparisons", "comparisons")


def cmd_campaign_events(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/events",
        query={
            "workspace_id": args.workspace_id,
            "after_cursor": args.after_cursor,
            "limit": args.limit,
        },
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="events")
    )


def cmd_campaign_metrics(args: argparse.Namespace) -> int:
    response, error = _campaign_request(
        args,
        "GET",
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}"
            f"/attempts/{_quoted_identifier(args.attempt_id)}/metrics"
        ),
        query={
            "workspace_id": args.workspace_id,
            "source": args.source,
            "metric_name": args.metric_name,
            "after_step": args.after_step,
            "limit": args.limit,
        },
    )
    return (
        error if error is not None else _emit_campaign_result(args, response, collection="metrics")
    )


def _ledger_get(
    args: argparse.Namespace,
    path: str,
    *,
    query: dict[str, Any],
    collection: str,
) -> int:
    response, error = _campaign_request(args, "GET", path, query=query)
    return (
        error if error is not None else _emit_campaign_result(args, response, collection=collection)
    )


def cmd_ledger_projects(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        "/ledger/projects",
        query={"workspace_id": args.workspace_id},
        collection="projects",
    )


def cmd_ledger_context(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        f"/ledger/projects/{_quoted_identifier(args.project_id)}/context",
        query={"workspace_id": args.workspace_id, "recent_limit": args.limit},
        collection="context",
    )


def cmd_ledger_runs(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        f"/ledger/projects/{_quoted_identifier(args.project_id)}/runs",
        query={"workspace_id": args.workspace_id, "status": args.status, "limit": args.limit},
        collection="runs",
    )


def cmd_ledger_run(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        (
            f"/ledger/projects/{_quoted_identifier(args.project_id)}"
            f"/runs/{_quoted_identifier(args.run_id)}"
        ),
        query={"workspace_id": args.workspace_id},
        collection="run",
    )


def cmd_ledger_trend(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        (
            f"/ledger/projects/{_quoted_identifier(args.project_id)}"
            f"/metrics/{_quoted_identifier(args.metric_name)}/trend"
        ),
        query={
            "workspace_id": args.workspace_id,
            "run_id": args.run_id,
            "limit": args.limit,
        },
        collection="trend",
    )


def cmd_ledger_evaluations(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        f"/ledger/projects/{_quoted_identifier(args.project_id)}/evaluations",
        query={
            "workspace_id": args.workspace_id,
            "run_id": args.run_id,
            "limit": args.limit,
        },
        collection="evaluations",
    )


def cmd_ledger_compare(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        f"/ledger/projects/{_quoted_identifier(args.project_id)}/compare",
        query={"workspace_id": args.workspace_id, "run_id": args.run_ids},
        collection="comparison",
    )


def cmd_ledger_events(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        f"/ledger/projects/{_quoted_identifier(args.project_id)}/events",
        query={
            "workspace_id": args.workspace_id,
            "after_cursor": args.after_cursor,
            "limit": args.limit,
        },
        collection="events",
    )


def cmd_ledger_health(args: argparse.Namespace) -> int:
    return _ledger_get(
        args,
        "/ledger/health",
        query={"workspace_id": args.workspace_id},
        collection="health",
    )


def _campaign_transition(args: argparse.Namespace, trigger: str) -> int:
    payload: dict[str, Any] = {
        "workspace_id": args.workspace_id,
        "expected_version": args.expected_version,
    }
    reason = getattr(args, "reason", None)
    if reason:
        payload["stop_reason"] = reason
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/{trigger}",
        payload,
    )


def cmd_campaign_start(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "start")


def cmd_campaign_pause(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "pause")


def cmd_campaign_resume(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "resume")


def cmd_campaign_cancel(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "cancel")


def cmd_campaign_create(args: argparse.Namespace) -> int:
    if args.template_id:
        if not args.campaign_id or not args.title:
            raise ValueError("template creation requires --campaign and --title")
        payload = {
            "workspace_id": args.workspace_id,
            "campaign_id": args.campaign_id,
            "title": args.title,
            "template_id": args.template_id,
        }
        if args.stop_rules:
            payload["stop_rules"] = _read_campaign_json(
                args.stop_rules, label="AutoResearch stop rules"
            )
        path = "/campaigns/from-template"
    else:
        document = _read_campaign_json(args.manifest, label="campaign manifest")
        allowed = {
            "campaign_id",
            "title",
            "kind",
            "objective",
            "target_model",
            "manifest",
        }
        if set(document).difference(allowed):
            raise ValueError("campaign manifest envelope has unsupported fields")
        payload = {"workspace_id": args.workspace_id, **document}
        if args.campaign_id:
            payload["campaign_id"] = args.campaign_id
        if args.title:
            payload["title"] = args.title
        if allowed.difference(payload):
            raise ValueError("campaign manifest envelope is incomplete")
        path = "/campaigns"
    return _campaign_post(args, path, payload)


def cmd_campaign_revise(args: argparse.Namespace) -> int:
    manifest = _read_campaign_json(args.manifest, label="campaign manifest")
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/manifest/revise",
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "manifest": manifest,
            "reason": args.reason,
        },
    )


def cmd_campaign_propose(args: argparse.Namespace) -> int:
    proposal = _read_campaign_json(args.proposal, label="study proposal")
    prohibited = {
        "workspace_id",
        "campaign_id",
        "planner_actor_id",
        "creation_sequence",
        "status",
        "actor",
        "profile",
        "autonomy_profile",
        "capabilities",
        "authorization",
    }
    if set(proposal).intersection(prohibited):
        raise ValueError("study proposal contains server-owned fields")
    role = getattr(args, "autoresearch_role", None)
    if role in {"candidate", "diagnostic"} and not args.parent_proposal_id:
        raise ValueError(f"AutoResearch {role} requires --parent-proposal")
    if role not in {"candidate", "diagnostic"} and args.parent_proposal_id:
        raise ValueError(
            "--parent-proposal is only valid for an AutoResearch candidate or diagnostic"
        )
    campaign_path = f"/campaigns/{_quoted_identifier(args.campaign_id)}"
    path = f"{campaign_path}/proposals"
    if role == "baseline":
        path = f"{campaign_path}/autoresearch/baseline"
    elif role == "candidate":
        path = f"{campaign_path}/autoresearch/candidates"
    elif role == "diagnostic":
        path = f"{campaign_path}/autoresearch/diagnostics"
    payload = {
        "workspace_id": args.workspace_id,
        "expected_version": args.expected_version,
        **proposal,
    }
    if role in {"candidate", "diagnostic"}:
        payload["parent_proposal_id"] = args.parent_proposal_id
    return _campaign_post(
        args,
        path,
        payload,
    )


def cmd_campaign_autoresearch_result(args: argparse.Namespace) -> int:
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/autoresearch/ingest-evaluation",
        {
            "workspace_id": args.workspace_id,
            "project_id": args.project_id,
            "evaluation_result_id": args.evaluation_result_id,
        },
    )


def cmd_research_conclude_family(args: argparse.Namespace) -> int:
    if (args.follow_up_family_id is None) != (args.follow_up_hypothesis is None):
        raise ValueError("--follow-up-family and --follow-up-hypothesis must be provided together")
    payload: dict[str, Any] = {
        "workspace_id": args.workspace_id,
        "expected_version": args.expected_version,
        "disposition": args.disposition,
        "summary": args.summary,
    }
    if args.follow_up_family_id is not None:
        payload["follow_up_family_id"] = args.follow_up_family_id
        payload["follow_up_hypothesis"] = args.follow_up_hypothesis
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/autoresearch/"
            f"hypothesis-families/{_quoted_identifier(args.hypothesis_family_id)}/conclude"
        ),
        payload,
    )


def cmd_campaign_code_lineage(args: argparse.Namespace) -> int:
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/proposals/"
            f"{_quoted_identifier(args.proposal_id)}/code-lineage/"
            f"{args.lineage_operation}"
        ),
        {"workspace_id": args.workspace_id},
    )


def cmd_campaign_withdraw_proposal(args: argparse.Namespace) -> int:
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/proposals/"
            f"{_quoted_identifier(args.proposal_id)}/withdraw"
        ),
        {"workspace_id": args.workspace_id, "expected_version": args.expected_version},
    )


def cmd_campaign_advance(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "advance")


def cmd_campaign_conclude(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "conclude")


def cmd_campaign_retry(args: argparse.Namespace) -> int:
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/actions/"
            f"{_quoted_identifier(args.action_id)}/retry"
        ),
        {"workspace_id": args.workspace_id, "expected_version": args.expected_version},
    )


def cmd_campaign_abandon_study(args: argparse.Namespace) -> int:
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/studies/"
            f"{_quoted_identifier(args.study_id)}/abandon"
        ),
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "reason": args.reason,
        },
    )


def cmd_campaign_amend_budget(args: argparse.Namespace) -> int:
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/budget/amend",
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "resource": args.resource,
            "delta": args.delta,
            "reason": args.reason,
        },
    )


def cmd_campaign_approve_source(args: argparse.Namespace) -> int:
    evidence = _read_campaign_json(args.evidence, label="source approval evidence")
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/sources/"
            f"{_quoted_identifier(args.source_id)}/approve"
        ),
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "evidence": evidence,
        },
    )


def cmd_campaign_force_stop(args: argparse.Namespace) -> int:
    identity = _read_campaign_json(
        args.expected_process,
        label="persisted remote process identity",
    )
    return _campaign_post(
        args,
        (
            f"/campaigns/{_quoted_identifier(args.campaign_id)}/actions/"
            f"{_quoted_identifier(args.action_id)}/force-stop"
        ),
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "expected_remote_process_identity": identity,
            "confirmed": True,
            "reason": args.reason,
        },
    )


def cmd_campaign_protected_lease(args: argparse.Namespace) -> int:
    return _campaign_transition(args, "protected-lease")


def cmd_campaign_protected_result(args: argparse.Namespace) -> int:
    result = _read_campaign_json(args.result_file, label="protected evaluation result")
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/protected-result",
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "result": result,
        },
    )


def cmd_campaign_promote(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "workspace_id": args.workspace_id,
        "expected_version": args.expected_version,
    }
    if args.override_reason:
        payload["override_reason"] = args.override_reason
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/promotion",
        payload,
    )


def cmd_campaign_export(args: argparse.Namespace) -> int:
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    supported = {"markdown", "json", "csv", "png", "docx", "pdf"}
    if not formats or len(formats) != len(set(formats)) or set(formats).difference(supported):
        raise ValueError("export formats must be a unique supported comma-separated list")
    return _campaign_post(
        args,
        f"/campaigns/{_quoted_identifier(args.campaign_id)}/export",
        {
            "workspace_id": args.workspace_id,
            "expected_version": args.expected_version,
            "formats": formats,
        },
    )


def _cli_agent_origin(args: argparse.Namespace) -> dict[str, str]:
    terminal_id = os.environ.get("BASHGYM_TERMINAL_ID")
    agent = getattr(args, "agent", None) or os.environ.get("BASHGYM_AGENT_KIND")
    origin = {"kind": "terminal" if terminal_id else "cli"}
    if terminal_id:
        origin["terminal_id"] = terminal_id
    if agent:
        origin["agent"] = agent
    return origin


def cmd_training_start(args: argparse.Namespace) -> int:
    from bashgym.api.schemas import TrainingRequest

    training_config: dict[str, Any] = {}
    if args.config:
        training_config = _read_campaign_json(args.config, label="training config")
        controlled_fields = {
            "strategy",
            "base_model",
            "dataset_path",
            "compute_target",
            "correlation_id",
            "origin",
            "tracking",
        }
        blocked_fields = sorted(set(training_config).intersection(controlled_fields))
        if blocked_fields:
            raise ValueError(
                "training config must not override CLI-controlled fields: "
                + ", ".join(blocked_fields)
            )
        unknown_fields = sorted(set(training_config).difference(TrainingRequest.model_fields))
        if unknown_fields:
            raise ValueError(
                "training config contains unsupported fields: " + ", ".join(unknown_fields)
            )

    payload: dict[str, Any] = {
        **training_config,
        "strategy": args.strategy.replace("-", "_"),
        "base_model": args.model,
        "origin": _cli_agent_origin(args),
    }
    if args.dataset_path:
        payload["dataset_path"] = args.dataset_path
    if args.compute_target:
        payload["compute_target"] = args.compute_target
    if args.correlation_id:
        payload["correlation_id"] = args.correlation_id
    if args.tracking_context:
        payload["tracking"] = _read_campaign_json(
            args.tracking_context, label="training tracking context"
        )
    for field in (
        "checkpoint_limit",
        "artifact_retention",
        "auto_push_hf",
        "hf_repo_name",
        "hf_private",
        "hf_upload_artifact",
    ):
        value = getattr(args, field)
        if value is not None:
            payload[field] = value
    payload = normalize_training_target_payload(payload)
    response = _workspace_http_json(args, "/training/start", method="POST", payload=payload)
    return _emit(response, as_json=bool(args.json))


def cmd_designer_start(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "pipeline": args.pipeline,
        "num_records": args.num_records,
        "seed_type": args.seed_type,
        "provider": args.provider,
        "origin": _cli_agent_origin(args),
    }
    if args.seed_source:
        payload["seed_source"] = args.seed_source
    if args.model:
        payload["text_model"] = args.model
    if args.provider_endpoint:
        payload["provider_endpoint"] = args.provider_endpoint
    if args.correlation_id:
        payload["correlation_id"] = args.correlation_id
    response = _workspace_http_json(
        args,
        "/factory/designer/create",
        method="POST",
        payload=payload,
    )
    return _emit(response, as_json=bool(args.json))


def cmd_designer_status(args: argparse.Namespace) -> int:
    path = (
        f"/factory/designer/jobs/{urllib.parse.quote(args.job_id)}"
        if args.job_id
        else f"/factory/designer/jobs?limit={args.limit}"
    )
    response = _workspace_http_json(args, path)
    if isinstance(response, list):
        response = {"title": "Data Designer Jobs", "jobs": response}
    return _emit(response, as_json=bool(args.json))


def build_parser() -> argparse.ArgumentParser:
    json_parent = argparse.ArgumentParser(add_help=False)
    json_parent.add_argument("--json", action="store_true", help="Emit a single JSON object")

    parser = argparse.ArgumentParser(
        prog="bashgym",
        description="BashGym agent CLI",
        parents=[json_parent],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser(
        "init", help="Initialize or resume the local research studio", parents=[json_parent]
    )
    init.add_argument(
        "--workspace-id", help="Workspace to create; resumes the saved workspace when omitted"
    )
    init.add_argument(
        "--agent-host",
        choices=("codex", "hermes", "claude"),
        help="Agent host; resumes the saved host or defaults to Codex",
    )
    init.add_argument(
        "--api-port",
        type=int,
        help="Loopback API port; resumes the saved port or defaults to 8003",
    )
    init.add_argument(
        "--no-service",
        action="store_true",
        help="Prepare access without installing or starting the API service",
    )
    init.set_defaults(func=cmd_studio_init)
    doctor = subparsers.add_parser(
        "doctor", help="Inspect local service and research readiness", parents=[json_parent]
    )
    doctor.set_defaults(func=cmd_studio_doctor)

    environments = subparsers.add_parser(
        "environments",
        help="Prepare verifiable coding tasks without launching compute",
        parents=[json_parent],
    )
    environments_sub = environments.add_subparsers(dest="environments_command", required=True)
    coding_build = environments_sub.add_parser("build-coding", parents=[json_parent])
    coding_build.add_argument("--output", required=True)
    coding_build.set_defaults(func=cmd_coding_environments)
    coding_inspect = environments_sub.add_parser("inspect-coding", parents=[json_parent])
    coding_inspect.add_argument("--dataset", required=True)
    coding_inspect.add_argument("--split", choices=("train", "dev", "confirmation"))
    coding_inspect.set_defaults(func=cmd_coding_environments)
    coding_export = environments_sub.add_parser("export-nemo", parents=[json_parent])
    coding_export.add_argument("--dataset", required=True)
    coding_export.add_argument("--output", required=True)
    coding_export.add_argument("--archive")
    coding_export.add_argument("--nemo-gym-revision", required=True)
    coding_export.add_argument("--bashgym-revision", required=True)
    coding_export.add_argument("--sandbox-image", required=True)
    coding_export.set_defaults(func=cmd_coding_environments)

    manifest = subparsers.add_parser(
        "manifest",
        help="Show agent-readable command map",
        parents=[json_parent],
    )
    manifest.set_defaults(func=cmd_manifest)

    operator = subparsers.add_parser(
        "operator",
        help="Run the installed BashGym operator preflight and context helpers",
        parents=[json_parent],
    )
    operator_sub = operator.add_subparsers(dest="operator_command", required=True)
    operator_doctor = operator_sub.add_parser(
        "doctor",
        help="Verify local operator abilities without mutation",
        parents=[json_parent],
    )
    operator_doctor.set_defaults(func=cmd_operator)
    operator_skills = operator_sub.add_parser(
        "skills",
        help="Install or verify BashGym's public skills in an agent host",
        description=(
            "Install or verify BashGym's public skills in an agent host. "
            "Home precedence: Codex uses CODEX_HOME, then ~/.codex; Claude uses "
            "CLAUDE_CONFIG_DIR, then CLAUDE_HOME, then ~/.claude; Hermes uses "
            "HERMES_HOME, then ~/.hermes. Each host installs under its selected "
            "home's skills directory. Use --host agents for "
            "<current project>/.agents/skills; it is never auto-detected."
        ),
        parents=[json_parent],
    )
    operator_skills_sub = operator_skills.add_subparsers(dest="skills_command", required=True)
    for skills_command in ("install", "check"):
        skills_parser = operator_skills_sub.add_parser(
            skills_command,
            description=operator_skills.description,
            parents=[json_parent],
        )
        skills_parser.add_argument(
            "--host",
            choices=("codex", "claude", "hermes", "agents"),
            help="Agent host (agents is project-local and always explicit)",
        )
        skills_parser.set_defaults(func=cmd_operator_skills)
    operator_context = operator_sub.add_parser(
        "context",
        help="Read live runtime and project-isolated ledger context",
        parents=[json_parent],
    )
    operator_context.add_argument("--workspace-id", required=True, type=_nonblank_identifier)
    operator_context.add_argument("--project", type=_nonblank_identifier)
    operator_context.add_argument("--limit", type=int, default=8)
    operator_context.set_defaults(func=cmd_operator)
    operator_workspace = operator_sub.add_parser(
        "workspace",
        help="Read one explicit workspace projection from the BashGym API",
        parents=[json_parent],
    )
    operator_workspace.add_argument("--workspace-id", required=True, type=_nonblank_identifier)
    operator_workspace.add_argument("--format", choices=("json", "markdown"), default="json")
    operator_workspace.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    operator_workspace.set_defaults(func=cmd_operator)
    operator_ledger = operator_sub.add_parser(
        "ledger",
        help="Read project-isolated local experiment context",
        parents=[json_parent],
    )
    operator_ledger.add_argument("--workspace-id", required=True, type=_nonblank_identifier)
    operator_ledger.add_argument("--project-id", type=_nonblank_identifier)
    operator_ledger.add_argument("--limit", type=int, default=20)
    operator_ledger.set_defaults(func=cmd_operator)
    operator_curate = operator_sub.add_parser(
        "curate",
        help="Write sanitized, idempotent GBrain activity receipts",
        parents=[json_parent],
    )
    curate_sub = operator_curate.add_subparsers(dest="curate_command", required=True)
    for curate_name in ("receipt", "context", "handoff"):
        curate_command = curate_sub.add_parser(curate_name, parents=[json_parent])
        curate_command.add_argument("input", help="JSON file path or - for stdin")
        curate_command.add_argument("--output-root", required=True)
        if curate_name == "context":
            curate_command.add_argument("--include-active-runs", action="store_true")
        else:
            curate_command.set_defaults(include_active_runs=False)
        curate_command.set_defaults(func=cmd_operator)
    operator_bridge = operator_sub.add_parser(
        "gbrain-bridge",
        help="Preview or publish a curated receipt through an ignored bridge profile",
        parents=[json_parent],
    )
    operator_bridge.add_argument("--profile", required=True)
    bridge_sub = operator_bridge.add_subparsers(dest="bridge_command", required=True)
    bridge_status = bridge_sub.add_parser("status", parents=[json_parent])
    bridge_status.set_defaults(func=cmd_operator)
    bridge_publish = bridge_sub.add_parser("publish", parents=[json_parent])
    bridge_publish.add_argument("--file", required=True)
    bridge_publish.add_argument("--relative", required=True)
    bridge_publish.add_argument("--execute", action="store_true")
    bridge_publish.add_argument("--sync", action="store_true")
    bridge_publish.set_defaults(func=cmd_operator)

    api = subparsers.add_parser(
        "api",
        help="Call a BashGym API path without shell-specific curl helpers",
        parents=[json_parent],
    )
    api.add_argument("method", choices=("GET", "POST", "PUT", "DELETE"))
    api.add_argument("path", help="Absolute backend path beginning with /api/")
    api.add_argument("--data-file", help="Portable UTF-8 JSON request body file (POST/PUT only)")
    api.add_argument(
        "--query",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable query argument encoded by BashGym (never use for credentials)",
    )
    api.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    api.set_defaults(func=cmd_api)

    workspace = subparsers.add_parser(
        "workspace",
        help="Canvas-aware workspace context and intent helpers",
        parents=[json_parent],
    )
    workspace_sub = workspace.add_subparsers(dest="workspace_command", required=True)

    workspace_context = workspace_sub.add_parser(
        "context",
        help="Read the live sanitized workspace canvas context from the backend",
        parents=[json_parent],
    )
    workspace_context.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="json",
        help="Response format to request",
    )
    workspace_context.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    workspace_context.set_defaults(func=cmd_workspace_context)

    workspace_emit = workspace_sub.add_parser(
        "emit",
        help="Emit a semantic canvas intent for the workspace orchestrator",
        parents=[json_parent],
    )
    workspace_emit.add_argument("--type", dest="event_type", required=True)
    workspace_emit.add_argument("--title", default="")
    workspace_emit.add_argument("--summary", default="")
    workspace_emit.add_argument("--correlation-id")
    workspace_emit.add_argument("--source-kind", default="terminal")
    workspace_emit.add_argument("--agent", default=os.environ.get("BASHGYM_AGENT_KIND", ""))
    workspace_emit.add_argument("--recipe", default="")
    workspace_emit.add_argument("--node-title", default="")
    workspace_emit.add_argument("--node-status", default="planned")
    workspace_emit.add_argument("--strategy", default="")
    workspace_emit.add_argument("--run-id", default="")
    workspace_emit.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    workspace_emit.set_defaults(func=cmd_workspace_emit)

    campaign = subparsers.add_parser(
        "campaign",
        help="Operate durable experiment campaigns through the authenticated API",
        parents=[json_parent],
    )
    campaign_sub = campaign.add_subparsers(dest="campaign_command", required=True)

    capture_script = campaign_sub.add_parser(
        "capture-script",
        help="Capture exact previously approved launcher bytes without changing its registration",
        parents=[json_parent],
    )
    capture_script.add_argument("--profile-id", required=True)
    capture_script.add_argument("--stage", required=True)
    capture_script.add_argument("--source", required=True)
    capture_script.set_defaults(func=cmd_campaign_capture_script)

    campaign_operator = campaign_sub.add_parser(
        "provision-local-operator",
        help="Provision a local human campaign operator credential into the secret store",
        parents=[json_parent],
    )
    operator_credential_default = os.environ.get("BASHGYM_CAMPAIGN_CREDENTIAL_REF")
    campaign_operator.add_argument(
        "--workspace-id",
        required=True,
        help="Single campaign workspace authorized for this local operator",
    )
    campaign_operator.add_argument(
        "--credential-ref",
        default=operator_credential_default,
        required=operator_credential_default is None,
        help=(
            "Opaque secret-store key to create (or BASHGYM_CAMPAIGN_CREDENTIAL_REF); "
            "raw tokens are never accepted"
        ),
    )
    campaign_operator.add_argument("--actor-id", default="local-operator")
    campaign_operator.add_argument(
        "--ttl-days",
        type=int,
        default=30,
        help="Refresh credential lifetime from 1 through 90 days (default: 30)",
    )
    campaign_operator.add_argument(
        "--data-dir",
        help="BashGym data root containing campaigns/campaigns.sqlite3",
    )
    campaign_operator.set_defaults(func=cmd_campaign_provision_local_operator)

    campaign_setup = campaign_sub.add_parser(
        "setup-autoresearch",
        help="Build and install an explicit revision-pinned AutoResearch definition",
        parents=[json_parent],
    )
    campaign_setup.add_argument("--template", dest="template_id", required=True)
    campaign_setup.add_argument("--template-revision", default="v1")
    campaign_setup.add_argument("--objective", required=True)
    campaign_setup.add_argument(
        "--model-ref",
        required=True,
        help="Trainable base URI plus immutable revision; no model is selected by default",
    )
    campaign_setup.add_argument(
        "--model-artifact-dir",
        help=(
            "Explicit local model snapshot to inspect before installation; "
            "never scans caches or downloads models"
        ),
    )
    campaign_setup.add_argument("--target-contract", dest="target_contract_key", required=True)
    campaign_setup.add_argument("--task", required=True)
    campaign_setup.add_argument("--dataset-version", dest="dataset_version_id", required=True)
    campaign_setup.add_argument("--compute-profile", dest="compute_profile_id", required=True)
    campaign_setup.add_argument(
        "--source-repository-profile",
        dest="source_repository_profile_id",
        required=True,
        help="Logical installation-owned source repository binding for code hypotheses",
    )
    campaign_setup.add_argument("--project", dest="ledger_project_id", required=True)
    campaign_setup.add_argument("--evaluation-suite", dest="evaluation_suite_id", required=True)
    campaign_setup.add_argument("--primary-metric", required=True)
    campaign_setup.add_argument(
        "--metric-direction", choices=("maximize", "minimize"), required=True
    )
    campaign_setup.add_argument("--budget-unit", required=True)
    campaign_setup.add_argument("--budget-limit", type=float, required=True)
    campaign_setup.add_argument("--max-attempts", type=int, required=True)
    campaign_setup.add_argument("--minimum-improvement", type=float, required=True)
    campaign_setup.add_argument("--target-metric", type=float)
    campaign_setup.add_argument("--deadline")
    campaign_setup.add_argument("--retention-days-failed", type=int, default=90)
    campaign_setup.add_argument(
        "--install-dir",
        help="Override the installation directory (default: BashGym user config)",
    )
    campaign_setup.add_argument(
        "--replace",
        action="store_true",
        help="Replace a different installed definition with the same template ID",
    )
    campaign_setup.set_defaults(func=cmd_campaign_setup_autoresearch)

    campaign_inspect_model = campaign_sub.add_parser(
        "inspect-model-artifact",
        help="Inspect one explicit local model snapshot for training readiness",
        parents=[json_parent],
    )
    campaign_inspect_model.add_argument(
        "--artifact-dir",
        required=True,
        help="Operator-selected local model snapshot; no caches are searched",
    )
    campaign_inspect_model.add_argument(
        "--model-id",
        required=True,
        help="Exact organization/repository identity expected for this snapshot",
    )
    campaign_inspect_model.add_argument(
        "--model-revision",
        required=True,
        help="Immutable 40- or 64-character content revision",
    )
    campaign_inspect_model.set_defaults(func=cmd_campaign_inspect_model_artifact)

    campaign_control_smoke = campaign_sub.add_parser(
        "control-smoke",
        help="Run the durable AutoResearch control path without a GPU or API key",
        parents=[json_parent],
    )
    campaign_control_smoke.add_argument(
        "--output-dir",
        help="Retain the isolated smoke database and artifacts in this directory",
    )
    campaign_control_smoke.set_defaults(func=cmd_campaign_control_smoke)

    campaign_activate = campaign_sub.add_parser(
        "activate-autoresearch",
        help=(
            "Plan or apply ledger, source, and registered SSH-compute bindings "
            "for an installed AutoResearch definition"
        ),
        parents=[json_parent],
    )
    campaign_activate.add_argument("--template", dest="template_id", required=True)
    campaign_activate.add_argument("--workspace-id", required=True)
    campaign_activate.add_argument("--device-id", required=True)
    campaign_activate.add_argument("--device-registry", help=argparse.SUPPRESS)
    campaign_activate.add_argument("--project-name", required=True)
    campaign_activate.add_argument("--project-description", default="")
    campaign_activate.add_argument("--owner-actor-id", required=True)
    campaign_activate.add_argument("--project-tag", action="append", default=[])
    campaign_activate.add_argument("--dataset-id", required=True)
    campaign_activate.add_argument("--dataset-name", required=True)
    campaign_activate.add_argument(
        "--remote-dataset-path",
        required=True,
        help="Absolute held-out dataset file already present on the registered SSH device",
    )
    campaign_activate.add_argument(
        "--dataset-content-digest",
        required=True,
        help="Exact SHA-256 of the registered held-out dataset",
    )
    campaign_activate.add_argument(
        "--dataset-source-id",
        required=True,
        help="Stable opaque ID used to derive the public ledger source URI",
    )
    campaign_activate.add_argument("--evaluator-file", required=True)
    campaign_activate.add_argument("--evaluation-input", action="append", default=[])
    campaign_activate.add_argument(
        "--evaluation-output",
        action="append",
        default=[],
        help="Additional confined evaluator output; standardized evaluation evidence is always included",
    )
    campaign_activate.add_argument("--evaluation-arg", action="append", default=[])
    campaign_activate.add_argument("--evaluation-budget-reservation", type=float, required=True)
    campaign_activate.add_argument(
        "--intermediate-checkpoint-limit",
        type=int,
        choices=range(0, 9),
        default=0,
        help=(
            "Retain and evaluate up to 8 intermediate checkpoints through the fixed "
            "AutoResearch evaluator ABI; 0 disables checkpoint trajectory evidence"
        ),
    )
    campaign_activate.add_argument("--evaluation-name", required=True)
    campaign_activate.add_argument(
        "--evaluator-known-good-case-id",
        help="Optional evaluator canary case that must pass before the baseline is accepted",
    )
    campaign_activate.add_argument(
        "--evaluator-known-bad-case-id",
        help="Optional evaluator canary case that must be rejected before the baseline is accepted",
    )
    campaign_activate.add_argument(
        "--baseline-repeat-count",
        type=int,
        choices=range(3, 11),
        help="Optional number of repeated baseline scores emitted by the evaluator",
    )
    campaign_activate.add_argument(
        "--maximum-baseline-spread",
        type=float,
        help="Optional largest accepted max-minus-min spread across repeated baseline scores",
    )
    campaign_activate.add_argument(
        "--remote-model-path",
        required=True,
        help="Existing immutable base-model directory on the registered SSH device; never downloaded",
    )
    campaign_activate.add_argument(
        "--model-source-id",
        help="Stable opaque ID for the registered remote base model",
    )
    campaign_activate.add_argument(
        "--model-artifact-receipt",
        help="JSON physical model artifact receipt matching the exact installed model revision; required for --apply",
    )
    campaign_activate.add_argument("--source-repository", required=True)
    campaign_activate.add_argument("--source-entrypoint", required=True)
    campaign_activate.add_argument(
        "--mutation-path",
        action="append",
        required=True,
        help="Approved source scope as trainer|gym|reward|evaluator=relative/path",
    )
    campaign_activate.add_argument("--training-script", required=True)
    campaign_activate.add_argument(
        "--training-input",
        action="append",
        default=[],
        help="Pinned runner config/input; the held-out evaluation dataset is never included",
    )
    campaign_activate.add_argument("--training-arg", action="append", default=[])
    campaign_activate.add_argument(
        "--data-build-script",
        help="Optional pinned Data Designer runner",
    )
    campaign_activate.add_argument("--data-build-input", action="append", default=[])
    campaign_activate.add_argument("--data-build-arg", action="append", default=[])
    campaign_activate.add_argument("--data-build-budget-reservation", type=float)
    campaign_activate.add_argument(
        "--diagnostic-script",
        help="Optional pinned runner for budgeted agent-authored diagnostic actions",
    )
    campaign_activate.add_argument(
        "--diagnostic-contract-file",
        help="Typed runner limits and open measurement capability manifest",
    )
    campaign_activate.add_argument(
        "--first-party-diagnostic-source-bundle",
        help=(
            "Pinned aggregate diagnostic receipts for BashGym's built-in scientific "
            "diagnostic runner"
        ),
    )
    campaign_activate.add_argument("--diagnostic-input", action="append", default=[])
    campaign_activate.add_argument("--diagnostic-arg", action="append", default=[])
    campaign_activate.add_argument("--diagnostic-budget-reservation", type=float)
    campaign_activate.add_argument("--python-executable", default="python3")
    campaign_activate.add_argument("--executor-profile", dest="executor_profile_id", required=True)
    campaign_activate.add_argument("--executor-profile-revision", type=int, default=1)
    campaign_activate.add_argument(
        "--smoke-budget-reservation",
        type=float,
        help="Optional preflight canary reservation; smoke is not required for every iteration",
    )
    campaign_activate.add_argument("--full-budget-reservation", type=float, required=True)
    campaign_activate.add_argument("--minimum-available-memory-gib", type=float, default=0.0)
    campaign_activate.add_argument("--minimum-available-disk-gib", type=float, default=50.0)
    campaign_activate.add_argument("--maximum-external-gpu-processes", type=int, default=0)
    campaign_activate.add_argument("--data-dir")
    campaign_activate.add_argument("--install-dir")
    campaign_activate.add_argument(
        "--apply",
        action="store_true",
        help="Write replay-safe ledger records and atomically merge the worker config",
    )
    campaign_activate.add_argument(
        "--install-worker",
        action="store_true",
        help="With --apply, install/start the per-user resident worker service",
    )
    campaign_activate.set_defaults(func=cmd_campaign_activate_autoresearch)

    campaign_registry_sync = campaign_sub.add_parser(
        "sync-autoresearch-registry",
        help="Plan or apply guided-setup bindings from existing activation records",
        parents=[json_parent],
    )
    campaign_registry_sync.add_argument("--workspace-id", required=True)
    campaign_registry_sync.add_argument(
        "--installation-id",
        help=(
            "Reviewed ins_<32-hex> identity. Plan mode generates one when omitted; "
            "apply requires the reviewed value explicitly."
        ),
    )
    campaign_registry_sync.add_argument(
        "--template", dest="template_ids", action="append", default=[]
    )
    campaign_registry_sync.add_argument("--data-dir")
    campaign_registry_sync.add_argument("--install-dir")
    campaign_registry_sync.add_argument("--worker-config")
    campaign_registry_sync.add_argument("--controller-owner-id")
    campaign_registry_sync.add_argument("--controller-lease-key-ref")
    campaign_registry_sync.add_argument(
        "--apply",
        action="store_true",
        help="Atomically write the explicit installation and logical binding registry",
    )
    campaign_registry_sync.set_defaults(func=cmd_campaign_sync_autoresearch_registry)

    nemo_setup = campaign_sub.add_parser(
        "setup-nemo-rl",
        help="Install an optional digest-pinned NeMo RL backend on registered private compute",
        parents=[json_parent],
    )
    nemo_setup.add_argument("--worker-config")
    nemo_setup.add_argument("--executor-profile", dest="executor_profile_id", required=True)
    nemo_setup.add_argument("--nemo-profile", dest="nemo_profile_id", required=True)
    nemo_setup.add_argument("--profile-revision", type=int, default=1)
    nemo_setup.add_argument("--release", required=True)
    nemo_setup.add_argument("--source-revision", required=True)
    nemo_setup.add_argument(
        "--image-reference",
        required=True,
        help="Platform image pinned as registry/path@sha256:<digest>",
    )
    nemo_setup.add_argument("--platform", choices=("linux/amd64", "linux/arm64"), required=True)
    nemo_setup.add_argument("--model-id", required=True)
    nemo_setup.add_argument("--model-revision", required=True)
    nemo_setup.add_argument(
        "--remote-model-path",
        required=True,
        help="Existing immutable model snapshot on registered compute; never downloads implicitly",
    )
    nemo_setup.add_argument(
        "--model-support-level",
        choices=("unsupported", "broad_api_compatible", "recipe_reproduced", "optimized"),
        required=True,
    )
    nemo_setup.add_argument(
        "--entrypoint",
        help=(
            "Pinned NeMo RL entrypoint; defaults to generic GRPO or the exact "
            "Gym GRPO entrypoint when --nemo-gym-bundle is supplied"
        ),
    )
    nemo_setup.add_argument("--recipe", required=True)
    nemo_setup.add_argument("--recipe-sha256", required=True)
    nemo_setup.add_argument("--dataset", required=True)
    nemo_setup.add_argument(
        "--nemo-gym-bundle",
        help="Deterministic, content-validated NeMo Gym bundle ZIP for this dedicated profile",
    )
    nemo_setup.add_argument(
        "--nemo-gym-resources-config",
        help="Bundle-relative resources-server YAML; inferred when the bundle has exactly one",
    )
    nemo_setup.add_argument("--verifier-id", required=True)
    nemo_setup.add_argument("--verifier-digest", required=True)
    nemo_setup.add_argument("--max-steps", type=int, default=10)
    nemo_setup.add_argument("--learning-rate", type=float, required=True)
    nemo_setup.add_argument("--gpu-count", type=int, default=1)
    nemo_setup.add_argument("--shared-memory-gib", type=int, default=16)
    nemo_setup.add_argument("--minimum-available-disk-gib", type=float, default=80.0)
    nemo_setup.add_argument(
        "--override",
        action="append",
        default=[],
        help="Exact non-controller-owned NeMo config override; repeat as needed",
    )
    nemo_setup.add_argument(
        "--pull-image",
        action="store_true",
        help="Explicitly pull the pinned image before probing; otherwise setup is read-only remotely",
    )
    nemo_setup.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing NeMo binding on this executor profile",
    )
    nemo_setup.add_argument(
        "--allow-training-stage-replacement",
        action="store_true",
        help=(
            "Acknowledge that initial setup replaces smoke/full stages; "
            "use only with a dedicated NeMo executor profile"
        ),
    )
    nemo_setup.set_defaults(func=cmd_campaign_setup_nemo_rl)

    campaign_connection = argparse.ArgumentParser(add_help=False)
    workspace_default = os.environ.get("BASHGYM_WORKSPACE_ID")
    credential_default = os.environ.get("BASHGYM_CAMPAIGN_CREDENTIAL_REF")
    from bashgym.config import get_bashgym_dir
    from bashgym.studio import read_profile

    try:
        studio_profile = read_profile(get_bashgym_dir())
    except (ValueError, OSError):
        studio_profile = None
    if studio_profile:
        workspace_default = workspace_default or studio_profile["workspace_id"]
        credential_default = credential_default or studio_profile["credential_ref"]
    campaign_connection.add_argument(
        "--workspace-id",
        default=workspace_default,
        required=workspace_default is None,
        help="Authorized campaign workspace (or BASHGYM_WORKSPACE_ID)",
    )
    campaign_connection.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE, saved studio, or localhost:8003)",
    )
    campaign_connection.add_argument(
        "--credential-ref",
        default=credential_default,
        required=credential_default is None,
        help="Secret-store key containing a refresh credential; never a raw token",
    )

    def add_campaign_mutation_arguments(
        command_parser: argparse.ArgumentParser,
        *,
        campaign: bool = True,
    ) -> None:
        if campaign:
            command_parser.add_argument("--campaign", dest="campaign_id", required=True)
        command_parser.add_argument("--expected-version", type=int, required=True)
        command_parser.add_argument("--idempotency-key", required=True)
        command_parser.add_argument("--correlation-id")

    campaign_list = campaign_sub.add_parser(
        "list",
        help="List campaigns visible to the authenticated actor",
        parents=[json_parent, campaign_connection],
    )
    campaign_list.add_argument("--status")
    campaign_list.add_argument("--kind")
    campaign_list.set_defaults(func=cmd_campaign_list)

    campaign_templates = campaign_sub.add_parser(
        "templates",
        help="List source-managed approved campaign templates",
        parents=[json_parent, campaign_connection],
    )
    campaign_templates.set_defaults(func=cmd_campaign_templates)

    campaign_doctor = campaign_sub.add_parser(
        "doctor",
        help="Check model, data, evaluator, private compute, and controller readiness",
        parents=[json_parent, campaign_connection],
    )
    campaign_doctor.add_argument("--template", dest="template_id", required=True)
    campaign_doctor.set_defaults(func=cmd_campaign_doctor)

    campaign_setup_context = campaign_sub.add_parser(
        "setup-context",
        help="Discover registered AutoResearch setup choices and resume one sealed session",
        parents=[json_parent, campaign_connection],
    )
    campaign_setup_context.add_argument("--session-id")
    campaign_setup_context.set_defaults(func=cmd_campaign_setup_context)

    campaign_setup_step = campaign_sub.add_parser(
        "setup-step",
        help="Record one ordered guided-setup choice",
        parents=[json_parent, campaign_connection],
    )
    campaign_setup_step.add_argument("--session-id", required=True)
    campaign_setup_step.add_argument("--expected-version", type=int, required=True)
    campaign_setup_step.add_argument(
        "--step",
        choices=("template", "installation", "model", "data", "compute", "evaluation"),
        required=True,
    )
    campaign_setup_step.add_argument("--selection-id", required=True)
    campaign_setup_step.add_argument("--idempotency-key", required=True)
    campaign_setup_step.set_defaults(func=cmd_campaign_setup_step)

    campaign_setup_doctor = campaign_sub.add_parser(
        "setup-doctor",
        help="Run the read-only doctor for one guided-setup draft",
        parents=[json_parent, campaign_connection],
    )
    campaign_setup_doctor.add_argument("--draft", required=True)
    campaign_setup_doctor.set_defaults(func=cmd_campaign_setup_doctor)

    campaign_setup_validate = campaign_sub.add_parser(
        "setup-validate",
        help="Seal a validated guided-setup draft without starting work",
        parents=[json_parent, campaign_connection],
    )
    campaign_setup_validate.add_argument("--draft", required=True)
    campaign_setup_validate.add_argument("--idempotency-key", required=True)
    campaign_setup_validate.set_defaults(func=cmd_campaign_setup_validate)

    campaign_setup_create = campaign_sub.add_parser(
        "setup-create",
        help="Atomically create a READY campaign from a sealed setup receipt",
        parents=[json_parent, campaign_connection],
    )
    campaign_setup_create.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_setup_create.add_argument("--title", required=True)
    campaign_setup_create.add_argument(
        "--validation-receipt", dest="validation_receipt_id", required=True
    )
    campaign_setup_create.add_argument("--idempotency-key", required=True)
    campaign_setup_create.add_argument("--correlation-id")
    campaign_setup_create.set_defaults(func=cmd_campaign_setup_create)

    campaign_status = campaign_sub.add_parser(
        "status",
        help="Read one campaign aggregate and next action",
        parents=[json_parent, campaign_connection],
    )
    campaign_status.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_status.set_defaults(func=cmd_campaign_status)

    campaign_control_room = campaign_sub.add_parser(
        "control-room",
        help="Read the authoritative visual snapshot used for native agent goals and resume",
        parents=[json_parent, campaign_connection],
    )
    campaign_control_room.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_control_room.set_defaults(func=cmd_campaign_control_room)

    campaign_autoresearch = campaign_sub.add_parser(
        "autoresearch",
        help="Read durable AutoResearch state, controls, and decisions",
        parents=[json_parent, campaign_connection],
    )
    campaign_autoresearch.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_autoresearch.set_defaults(func=cmd_campaign_autoresearch)

    campaign_manifest = campaign_sub.add_parser(
        "manifest",
        help="Read one immutable campaign manifest revision",
        parents=[json_parent, campaign_connection],
    )
    campaign_manifest.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_manifest.add_argument("--revision", type=int, required=True)
    campaign_manifest.set_defaults(func=cmd_campaign_manifest)

    campaign_evidence = campaign_sub.add_parser(
        "evidence",
        help="Read the bounded planner-safe evidence snapshot",
        parents=[json_parent, campaign_connection],
    )
    campaign_evidence.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_evidence.set_defaults(func=cmd_campaign_evidence)

    campaign_ledger = campaign_sub.add_parser(
        "ledger",
        help="Read project-isolated runs, evaluations, artifacts, and decisions linked to a campaign",
        parents=[json_parent, campaign_connection],
    )
    campaign_ledger.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_ledger.set_defaults(func=cmd_campaign_ledger)

    campaign_artifacts = campaign_sub.add_parser(
        "artifacts",
        help="List bounded campaign artifact metadata",
        parents=[json_parent, campaign_connection],
    )
    campaign_artifacts.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_artifacts.set_defaults(func=cmd_campaign_artifacts)

    campaign_proposals = campaign_sub.add_parser(
        "proposals",
        help="List bounded campaign study proposals",
        parents=[json_parent, campaign_connection],
    )
    campaign_proposals.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_proposals.set_defaults(func=cmd_campaign_proposals)

    campaign_studies = campaign_sub.add_parser(
        "studies",
        help="List persisted campaign studies and stage cursors",
        parents=[json_parent, campaign_connection],
    )
    campaign_studies.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_studies.set_defaults(func=cmd_campaign_studies)

    campaign_attempts = campaign_sub.add_parser(
        "attempts",
        help="List persisted execution attempts for a campaign",
        parents=[json_parent, campaign_connection],
    )
    campaign_attempts.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_attempts.set_defaults(func=cmd_campaign_attempts)

    campaign_comparisons = campaign_sub.add_parser(
        "comparisons",
        help="List persisted development comparisons for a campaign",
        parents=[json_parent, campaign_connection],
    )
    campaign_comparisons.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_comparisons.set_defaults(func=cmd_campaign_comparisons)

    campaign_events = campaign_sub.add_parser(
        "events",
        help="Read campaign events after a durable cursor",
        parents=[json_parent, campaign_connection],
    )
    campaign_events.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_events.add_argument("--after-cursor", type=int, default=0)
    campaign_events.add_argument("--limit", type=int, default=200)
    campaign_events.set_defaults(func=cmd_campaign_events)

    campaign_metrics = campaign_sub.add_parser(
        "metrics",
        help="Read one bounded, source-specific metric series",
        parents=[json_parent, campaign_connection],
    )
    campaign_metrics.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_metrics.add_argument("--attempt", dest="attempt_id", required=True)
    campaign_metrics.add_argument("--source", required=True)
    campaign_metrics.add_argument("--metric", dest="metric_name", required=True)
    campaign_metrics.add_argument("--after-step", type=int, default=-1)
    campaign_metrics.add_argument("--limit", type=int, default=2000)
    campaign_metrics.set_defaults(func=cmd_campaign_metrics)

    campaign_create = campaign_sub.add_parser(
        "create",
        help="Create a campaign from an approved template or a typed JSON envelope",
        parents=[json_parent, campaign_connection],
    )
    create_source = campaign_create.add_mutually_exclusive_group(required=True)
    create_source.add_argument("--template", dest="template_id")
    create_source.add_argument("--manifest")
    campaign_create.add_argument("--campaign", dest="campaign_id")
    campaign_create.add_argument("--title")
    campaign_create.add_argument(
        "--stop-rules",
        help="Typed AutoResearch stop-rule JSON; required by AutoResearch templates",
    )
    campaign_create.add_argument("--idempotency-key", required=True)
    campaign_create.add_argument("--correlation-id")
    campaign_create.set_defaults(func=cmd_campaign_create)

    campaign_revise = campaign_sub.add_parser(
        "revise",
        help="Create an immutable campaign manifest revision",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_revise)
    campaign_revise.add_argument("--manifest", required=True)
    campaign_revise.add_argument("--reason", required=True)
    campaign_revise.set_defaults(func=cmd_campaign_revise)

    campaign_propose = campaign_sub.add_parser(
        "propose",
        help="Submit a typed JSON study proposal for server-side validation",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_propose)
    campaign_propose.add_argument("--proposal", required=True)
    campaign_propose.add_argument(
        "--autoresearch-role",
        choices=("baseline", "candidate", "diagnostic"),
        help="Submit through the baseline-first AutoResearch policy boundary",
    )
    campaign_propose.add_argument(
        "--parent-proposal",
        dest="parent_proposal_id",
        help="Reference proposal ID for an AutoResearch candidate or diagnostic",
    )
    campaign_propose.set_defaults(func=cmd_campaign_propose)

    campaign_autoresearch_result = campaign_sub.add_parser(
        "autoresearch-result",
        help="Ingest an authoritative ledger evaluation into AutoResearch",
        parents=[json_parent, campaign_connection],
    )
    campaign_autoresearch_result.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_autoresearch_result.add_argument("--project", dest="project_id", required=True)
    campaign_autoresearch_result.add_argument(
        "--evaluation-result", dest="evaluation_result_id", required=True
    )
    campaign_autoresearch_result.add_argument("--idempotency-key", required=True)
    campaign_autoresearch_result.add_argument("--correlation-id")
    campaign_autoresearch_result.set_defaults(func=cmd_campaign_autoresearch_result)

    campaign_start = campaign_sub.add_parser(
        "start",
        help="Start a ready campaign",
        parents=[json_parent, campaign_connection],
    )
    campaign_start.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_start.add_argument("--expected-version", type=int, required=True)
    campaign_start.add_argument("--idempotency-key", required=True)
    campaign_start.add_argument("--correlation-id")
    campaign_start.set_defaults(func=cmd_campaign_start)

    campaign_pause = campaign_sub.add_parser(
        "pause",
        help="Pause campaign scheduling",
        parents=[json_parent, campaign_connection],
    )
    campaign_pause.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_pause.add_argument("--expected-version", type=int, required=True)
    campaign_pause.add_argument("--idempotency-key", required=True)
    campaign_pause.add_argument("--correlation-id")
    campaign_pause.add_argument("--reason", required=True)
    campaign_pause.set_defaults(func=cmd_campaign_pause)

    campaign_resume = campaign_sub.add_parser(
        "resume",
        help="Resume a paused campaign",
        parents=[json_parent, campaign_connection],
    )
    campaign_resume.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_resume.add_argument("--expected-version", type=int, required=True)
    campaign_resume.add_argument("--idempotency-key", required=True)
    campaign_resume.add_argument("--correlation-id")
    campaign_resume.set_defaults(func=cmd_campaign_resume)

    campaign_cancel = campaign_sub.add_parser(
        "cancel",
        help="Cancel a campaign and preserve its evidence",
        parents=[json_parent, campaign_connection],
    )
    campaign_cancel.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_cancel.add_argument("--expected-version", type=int, required=True)
    campaign_cancel.add_argument("--idempotency-key", required=True)
    campaign_cancel.add_argument("--correlation-id")
    campaign_cancel.add_argument("--reason", required=True)
    campaign_cancel.set_defaults(func=cmd_campaign_cancel)

    campaign_advance = campaign_sub.add_parser(
        "advance",
        help="Request one deterministic controller advance",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_advance)
    campaign_advance.set_defaults(func=cmd_campaign_advance)

    campaign_conclude = campaign_sub.add_parser(
        "conclude",
        help="Conclude a campaign without promotion after evidence checks",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_conclude)
    campaign_conclude.add_argument("--reason", required=True)
    campaign_conclude.set_defaults(func=cmd_campaign_conclude)

    campaign_retry = campaign_sub.add_parser(
        "retry",
        help="Create one policy-bounded retry attempt for an action",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_retry)
    campaign_retry.add_argument("--action", dest="action_id", required=True)
    campaign_retry.set_defaults(func=cmd_campaign_retry)

    campaign_protected = campaign_sub.add_parser(
        "protected-lease",
        help="Request the server-mediated one-time protected evaluation lease",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_protected)
    campaign_protected.set_defaults(func=cmd_campaign_protected_lease)

    campaign_protected_result = campaign_sub.add_parser(
        "protected-result",
        help="Record one candidate-locked protected evaluation result",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_protected_result)
    campaign_protected_result.add_argument("--result-file", required=True)
    campaign_protected_result.set_defaults(func=cmd_campaign_protected_result)

    campaign_promote = campaign_sub.add_parser(
        "promote",
        help="Compute and record the server-authorized promotion decision",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_promote)
    campaign_promote.add_argument("--override-reason")
    campaign_promote.set_defaults(func=cmd_campaign_promote)

    campaign_export = campaign_sub.add_parser(
        "export",
        help="Request reproducible campaign evidence exports",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_export)
    campaign_export.add_argument("--formats", required=True)
    campaign_export.set_defaults(func=cmd_campaign_export)

    campaign_proposal = campaign_sub.add_parser("proposal", help="Manage study proposals")
    campaign_proposal_sub = campaign_proposal.add_subparsers(
        dest="campaign_proposal_command", required=True
    )
    campaign_withdraw = campaign_proposal_sub.add_parser(
        "withdraw",
        help="Withdraw a still-submitted proposal",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_withdraw)
    campaign_withdraw.add_argument("--proposal", dest="proposal_id", required=True)
    campaign_withdraw.set_defaults(func=cmd_campaign_withdraw_proposal)

    for operation in ("prepare", "capture"):
        lineage = campaign_proposal_sub.add_parser(
            f"lineage-{operation}",
            help=(
                "Prepare the private code-hypothesis worktree"
                if operation == "prepare"
                else "Capture one approved code-hypothesis commit"
            ),
            parents=[json_parent, campaign_connection],
        )
        lineage.add_argument("--campaign", dest="campaign_id", required=True)
        lineage.add_argument("--proposal", dest="proposal_id", required=True)
        lineage.add_argument("--idempotency-key", required=True)
        lineage.add_argument("--correlation-id")
        lineage.set_defaults(
            func=cmd_campaign_code_lineage,
            lineage_operation=operation,
        )

    campaign_study = campaign_sub.add_parser("study", help="Manage campaign studies")
    campaign_study_sub = campaign_study.add_subparsers(dest="campaign_study_command", required=True)
    campaign_study_status = campaign_study_sub.add_parser(
        "status",
        help="Read one persisted study and its current stage status",
        parents=[json_parent, campaign_connection],
    )
    campaign_study_status.add_argument("--campaign", dest="campaign_id", required=True)
    campaign_study_status.add_argument("--study", dest="study_id", required=True)
    campaign_study_status.set_defaults(func=cmd_campaign_study)

    campaign_abandon = campaign_study_sub.add_parser(
        "abandon",
        help="Abandon a nonterminal study with an auditable reason",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_abandon)
    campaign_abandon.add_argument("--study", dest="study_id", required=True)
    campaign_abandon.add_argument("--reason", required=True)
    campaign_abandon.set_defaults(func=cmd_campaign_abandon_study)

    campaign_budget = campaign_sub.add_parser("budget", help="Manage campaign budgets")
    campaign_budget_sub = campaign_budget.add_subparsers(
        dest="campaign_budget_command", required=True
    )
    campaign_amend = campaign_budget_sub.add_parser(
        "amend",
        help="Append an authorized campaign budget adjustment",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_amend)
    campaign_amend.add_argument("--resource", required=True)
    campaign_amend.add_argument("--delta", type=float, required=True)
    campaign_amend.add_argument("--reason", required=True)
    campaign_amend.set_defaults(func=cmd_campaign_amend_budget)

    campaign_source = campaign_sub.add_parser("source", help="Manage campaign data sources")
    campaign_source_sub = campaign_source.add_subparsers(
        dest="campaign_source_command", required=True
    )
    campaign_approve = campaign_source_sub.add_parser(
        "approve",
        help="Record typed external-source approval evidence",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_approve)
    campaign_approve.add_argument("--source", dest="source_id", required=True)
    campaign_approve.add_argument("--evidence", required=True)
    campaign_approve.set_defaults(func=cmd_campaign_approve_source)

    campaign_action = campaign_sub.add_parser("action", help="Manage campaign actions")
    campaign_action_sub = campaign_action.add_subparsers(
        dest="campaign_action_command", required=True
    )
    campaign_force_stop = campaign_action_sub.add_parser(
        "force-stop",
        help="Force-stop only the exact persisted remote process identity",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(campaign_force_stop)
    campaign_force_stop.add_argument("--action", dest="action_id", required=True)
    campaign_force_stop.add_argument(
        "--expected-process",
        required=True,
        help="JSON file containing the complete persisted remote process identity",
    )
    campaign_force_stop.add_argument("--reason", required=True)
    campaign_force_stop.add_argument("--confirm", action="store_true", required=True)
    campaign_force_stop.set_defaults(func=cmd_campaign_force_stop)

    research = subparsers.add_parser(
        "research",
        help="Run the simple prepare, inspect, iterate, and report AutoResearch workflow",
        parents=[json_parent],
    )
    research_sub = research.add_subparsers(dest="research_command", required=True)

    research_onboard = research_sub.add_parser(
        "onboard",
        help="Plan or apply one resumable AutoResearch setup contract without Start",
        parents=[json_parent],
    )
    research_onboard.add_argument("--contract", required=True)
    research_onboard.add_argument(
        "--apply",
        action="store_true",
        help="Apply the exact contract and stop after the campaign reaches READY",
    )
    research_onboard.set_defaults(func=cmd_research_onboard)

    research_prepare = research_sub.add_parser(
        "prepare",
        help="Resume guided preparation without starting compute",
        parents=[json_parent, campaign_connection],
    )
    research_prepare.add_argument("--session-id")
    research_prepare.add_argument(
        "--template-id", help="Compile an exact installed template from approved registered inputs"
    )
    research_prepare.add_argument(
        "--definition-digest", help="Exact installed template digest from setup context"
    )
    research_prepare.add_argument("--expected-version", type=int)
    research_prepare.add_argument("--onboarding-id")
    research_prepare.add_argument("--campaign-id")
    research_prepare.add_argument("--campaign-title")
    research_prepare.add_argument(
        "--stop-rules", help="JSON file with explicit scientific stop limits"
    )
    research_prepare.add_argument(
        "--controller-lease-key-ref", help="Existing private controller lease secret reference"
    )
    research_prepare.add_argument(
        "--write-inputs",
        action="store_true",
        help="Save validated private inputs for later research onboard --apply",
    )
    research_prepare.set_defaults(func=cmd_research_prepare)

    research_context = research_sub.add_parser(
        "context",
        help="Collect bounded paper and repository citations for one proposal",
        parents=[json_parent, campaign_connection],
    )
    research_context.add_argument("--campaign", dest="campaign_id", required=True)
    research_context.add_argument("--proposal", dest="proposal_id", required=True)
    research_context.add_argument("--query", required=True)
    research_context.add_argument(
        "--categories",
        choices=(
            "research",
            "github",
            "pdf",
            "research,github",
            "research,pdf",
            "github,pdf",
            "research,github,pdf",
        ),
        default="research",
    )
    research_context.add_argument("--limit", type=int, choices=range(1, 11), default=5)
    research_context.set_defaults(func=cmd_research_context)

    research_state = research_sub.add_parser(
        "state",
        help="Read the native-agent goal brief and Markdown progress view",
        parents=[json_parent, campaign_connection],
    )
    research_state.add_argument("--campaign", dest="campaign_id", required=True)
    research_state.set_defaults(func=cmd_research_state)

    research_failures = research_sub.add_parser(
        "failures",
        help="Compare bounded evaluator-authored failure categories",
        parents=[json_parent, campaign_connection],
    )
    research_failures.add_argument("--campaign", dest="campaign_id", required=True)
    research_failures.set_defaults(func=cmd_research_failures)

    research_wait = research_sub.add_parser(
        "wait",
        help="Wait briefly for durable research progress or the next agent action",
        parents=[json_parent, campaign_connection],
    )
    research_wait.add_argument("--campaign", dest="campaign_id", required=True)
    research_wait.add_argument("--after-cursor", type=int, default=0)
    research_wait.add_argument("--timeout-seconds", type=int, choices=range(1, 56), default=30)
    research_wait.set_defaults(func=cmd_research_wait)

    research_start = research_sub.add_parser(
        "start",
        help="Start an explicitly prepared AutoResearch campaign",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(research_start)
    research_start.set_defaults(func=cmd_campaign_start)

    research_submit = research_sub.add_parser(
        "submit-iteration",
        help="Submit one baseline, candidate, or diagnostic iteration",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(research_submit)
    research_submit.add_argument("--proposal", required=True)
    research_submit.add_argument(
        "--role",
        dest="autoresearch_role",
        choices=("baseline", "candidate", "diagnostic"),
        required=True,
    )
    research_submit.add_argument(
        "--parent-proposal",
        dest="parent_proposal_id",
        help="Reference proposal ID; required for a candidate or diagnostic",
    )
    research_submit.set_defaults(func=cmd_campaign_propose)

    research_clone = research_sub.add_parser(
        "clone-study",
        help="Prefill a new proposal from a persisted study and report the diff",
        parents=[json_parent, campaign_connection],
    )
    research_clone.add_argument("--campaign", dest="campaign_id", required=True)
    research_clone.add_argument("--study", dest="study_id", required=True)
    research_clone.add_argument("--proposal-id", required=True)
    research_clone.add_argument(
        "--set",
        dest="set_changes",
        action="append",
        metavar="KEY=JSON",
        help="Override one cloneable field; repeatable; overrides --changes on the same key",
    )
    research_clone.add_argument(
        "--changes",
        dest="changes_path",
        help="JSON file of changes; a --set value for the same key overrides it",
    )
    research_clone.add_argument(
        "--output", help="Write the prefilled submission here for research submit-iteration"
    )
    research_clone.set_defaults(func=cmd_research_clone_study)

    research_conclude_family = research_sub.add_parser(
        "conclude-family",
        help="Record an evidence-bound conclusion for one completed hypothesis family",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(research_conclude_family)
    research_conclude_family.add_argument("--family", dest="hypothesis_family_id", required=True)
    research_conclude_family.add_argument(
        "--disposition",
        choices=("supported", "exhausted", "inconclusive"),
        required=True,
    )
    research_conclude_family.add_argument("--summary", required=True)
    research_conclude_family.add_argument("--follow-up-family", dest="follow_up_family_id")
    research_conclude_family.add_argument("--follow-up-hypothesis", dest="follow_up_hypothesis")
    research_conclude_family.set_defaults(func=cmd_research_conclude_family)

    research_report = research_sub.add_parser(
        "report",
        help="Request reproducible AutoResearch report artifacts",
        parents=[json_parent, campaign_connection],
    )
    add_campaign_mutation_arguments(research_report)
    research_report.add_argument("--formats", default="markdown,json")
    research_report.set_defaults(func=cmd_campaign_export)

    service = subparsers.add_parser(
        "service",
        help="Inspect resident BashGym process liveness without opening the UI",
        parents=[json_parent],
    )
    service_sub = service.add_subparsers(dest="service_command", required=True)
    service_status = service_sub.add_parser(
        "status",
        help="Read headless API and campaign-worker liveness",
        parents=[json_parent],
    )
    service_status.set_defaults(func=cmd_service_status)

    ledger = subparsers.add_parser(
        "ledger",
        help="Inspect project-isolated ML experiment history through the authenticated API",
        parents=[json_parent],
    )
    ledger_sub = ledger.add_subparsers(dest="ledger_command", required=True)

    ledger_projects = ledger_sub.add_parser(
        "projects",
        help="List projects in the authorized workspace",
        parents=[json_parent, campaign_connection],
    )
    ledger_projects.set_defaults(func=cmd_ledger_projects)

    ledger_context = ledger_sub.add_parser(
        "context",
        help="Read structured project status, health, history, and evidence references",
        parents=[json_parent, campaign_connection],
    )
    ledger_context.add_argument("--project", dest="project_id", required=True)
    ledger_context.add_argument("--limit", type=int, default=20)
    ledger_context.set_defaults(func=cmd_ledger_context)

    ledger_runs = ledger_sub.add_parser(
        "runs",
        help="List official training/evaluation runs for one project",
        parents=[json_parent, campaign_connection],
    )
    ledger_runs.add_argument("--project", dest="project_id", required=True)
    ledger_runs.add_argument("--status")
    ledger_runs.add_argument("--limit", type=int, default=100)
    ledger_runs.set_defaults(func=cmd_ledger_runs)

    ledger_run = ledger_sub.add_parser(
        "run",
        help="Inspect one run and its attempts, evaluations, and artifacts",
        parents=[json_parent, campaign_connection],
    )
    ledger_run.add_argument("--project", dest="project_id", required=True)
    ledger_run.add_argument("--run", dest="run_id", required=True)
    ledger_run.set_defaults(func=cmd_ledger_run)

    ledger_trend = ledger_sub.add_parser(
        "trend",
        help="Read a metric series and deterministic trend summary",
        parents=[json_parent, campaign_connection],
    )
    ledger_trend.add_argument("--project", dest="project_id", required=True)
    ledger_trend.add_argument("--metric", dest="metric_name", required=True)
    ledger_trend.add_argument("--run", dest="run_id")
    ledger_trend.add_argument("--limit", type=int, default=5000)
    ledger_trend.set_defaults(func=cmd_ledger_trend)

    ledger_evaluations = ledger_sub.add_parser(
        "evaluations",
        help="List evaluation results for one project or run",
        parents=[json_parent, campaign_connection],
    )
    ledger_evaluations.add_argument("--project", dest="project_id", required=True)
    ledger_evaluations.add_argument("--run", dest="run_id")
    ledger_evaluations.add_argument("--limit", type=int, default=200)
    ledger_evaluations.set_defaults(func=cmd_ledger_evaluations)

    ledger_compare = ledger_sub.add_parser(
        "compare",
        help="Compare runs only where evaluation-suite contracts are identical",
        parents=[json_parent, campaign_connection],
    )
    ledger_compare.add_argument("--project", dest="project_id", required=True)
    ledger_compare.add_argument("--run", dest="run_ids", action="append", required=True)
    ledger_compare.set_defaults(func=cmd_ledger_compare)

    ledger_events = ledger_sub.add_parser(
        "events",
        help="Read the cursor-based sync envelope for GBrain or an optional cloud sink",
        parents=[json_parent, campaign_connection],
    )
    ledger_events.add_argument("--project", dest="project_id", required=True)
    ledger_events.add_argument("--after-cursor", type=int, default=0)
    ledger_events.add_argument("--limit", type=int, default=200)
    ledger_events.set_defaults(func=cmd_ledger_events)

    ledger_health = ledger_sub.add_parser(
        "health",
        help="Check database integrity, migration state, WAL, cursor, and record counts",
        parents=[json_parent, campaign_connection],
    )
    ledger_health.set_defaults(func=cmd_ledger_health)

    designer = subparsers.add_parser(
        "designer",
        help="Start and inspect tracked Data Designer jobs",
        parents=[json_parent],
    )
    designer_sub = designer.add_subparsers(dest="designer_command", required=True)

    designer_start = designer_sub.add_parser(
        "start",
        help="Start a Data Designer generation job",
        parents=[json_parent],
    )
    designer_start.add_argument("--pipeline", default="coding_agent_sft")
    designer_start.add_argument("--num-records", type=int, default=100)
    designer_start.add_argument(
        "--seed-type",
        default="traces",
        choices=["traces", "agent_rollouts", "huggingface", "file", "unstructured"],
    )
    designer_start.add_argument("--seed-source")
    designer_start.add_argument("--model", help="Text model override")
    designer_start.add_argument("--provider", default="nvidia")
    designer_start.add_argument("--provider-endpoint")
    designer_start.add_argument("--correlation-id")
    designer_start.add_argument("--agent", default=os.environ.get("BASHGYM_AGENT_KIND", ""))
    designer_start.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    designer_start.set_defaults(func=cmd_designer_start)

    designer_status = designer_sub.add_parser(
        "status",
        help="Read one job or list recent jobs",
        parents=[json_parent],
    )
    designer_status.add_argument("--job-id")
    designer_status.add_argument("--limit", type=int, default=20)
    designer_status.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    designer_status.set_defaults(func=cmd_designer_status)

    training = subparsers.add_parser(
        "training",
        help="Training docs and setup helpers",
        parents=[json_parent],
    )
    training_sub = training.add_subparsers(dest="training_command", required=True)

    compare_recipes = training_sub.add_parser(
        "compare-recipes",
        help="Compare two measured optimization runs with matching input contracts",
        parents=[json_parent],
    )
    compare_recipes.add_argument("--baseline", required=True, help="Baseline run record JSON")
    compare_recipes.add_argument("--candidate", required=True, help="Candidate run record JSON")
    compare_recipes.set_defaults(func=cmd_training_compare_recipes)

    training_start = training_sub.add_parser(
        "start",
        help="Start a tracked training run",
        parents=[json_parent],
    )
    training_start.add_argument(
        "--strategy",
        default="sft",
        choices=[
            "sft",
            "dpo",
            "grpo",
            "rlvr",
            "distillation",
            "session_distillation",
            "session-distillation",
        ],
    )
    training_start.add_argument("--model", required=True, help="Base model identifier")
    training_start.add_argument("--dataset-path")
    training_start.add_argument("--compute-target")
    training_start.add_argument("--correlation-id")
    training_start.add_argument(
        "--tracking-context",
        help=(
            "JSON file with exact project, experiment, model-version, dataset-version, "
            "and environment IDs for an official ledger run"
        ),
    )
    training_start.add_argument(
        "--config",
        help="JSON object with additional validated TrainingRequest fields",
    )
    training_start.add_argument("--checkpoint-limit", type=int, choices=range(1, 21))
    training_start.add_argument(
        "--artifact-retention",
        choices=["adapter_only", "adapter_checkpoint", "deployable", "full_run"],
    )
    training_start.add_argument(
        "--auto-push-hf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload the selected final artifact to Hugging Face after success",
    )
    training_start.add_argument("--hf-repo-name")
    hf_visibility = training_start.add_mutually_exclusive_group()
    hf_visibility.add_argument(
        "--hf-private",
        dest="hf_private",
        action="store_true",
        default=None,
        help="Create or use a private Hugging Face model repository",
    )
    hf_visibility.add_argument(
        "--hf-public",
        dest="hf_private",
        action="store_false",
        default=None,
        help="Create or use a public Hugging Face model repository (requires approval)",
    )
    training_start.add_argument(
        "--hf-upload-artifact",
        choices=["auto", "adapter", "merged"],
    )
    training_start.add_argument("--agent", default=os.environ.get("BASHGYM_AGENT_KIND", ""))
    training_start.add_argument(
        "--api-base",
        help="Backend /api base URL (default: BASHGYM_API_BASE or http://localhost:8003/api)",
    )
    training_start.set_defaults(func=cmd_training_start)

    docs = training_sub.add_parser(
        "docs",
        help="List or read training docs",
        parents=[json_parent],
    )
    docs.add_argument("--topic", choices=sorted(DOCS), help="Doc topic to read")
    docs.add_argument(
        "--include-content",
        action="store_true",
        help="Include full markdown in non-JSON output",
    )
    docs.set_defaults(func=cmd_training_docs)

    capabilities = training_sub.add_parser(
        "capabilities",
        help="Show structured training/eval/backend capability matrix",
        parents=[json_parent],
    )
    capabilities.set_defaults(func=cmd_training_capabilities)

    plan = training_sub.add_parser(
        "plan",
        help="Recommend starting training settings",
        parents=[json_parent],
    )
    plan.add_argument(
        "--strategy",
        default="sft",
        choices=[
            "sft",
            "dpo",
            "grpo",
            "rlvr",
            "distillation",
            "dppo",
            "reward-model",
            "reward_model",
            "rm",
            "preference-rm",
            "orm",
            "prm",
            "world-model",
            "session",
            "session-distill",
            "session-distillation",
        ],
    )
    plan.add_argument(
        "--hardware",
        default="local_12gb",
        choices=[
            "local_12gb",
            "local_24gb",
            "private_compute",
            "private-compute",
            "remote",
            "remote_gpu",
            "cloud",
        ],
    )
    plan.add_argument(
        "--data",
        default="gold_traces",
        choices=["gold_traces", "small", "custom_jsonl", "terminal_envs", "security"],
    )
    plan.set_defaults(func=cmd_training_plan)

    analyze = training_sub.add_parser(
        "analyze",
        help="Analyze training run metrics and evidence",
        parents=[json_parent],
    )
    analyze.add_argument("--run-id", help="Run id under --models-dir, usually data/models/<run-id>")
    analyze.add_argument(
        "--models-dir", default="data/models", help="Directory containing training runs"
    )
    analyze.add_argument("--metrics", help="Direct path to a metrics.jsonl artifact")
    analyze.add_argument("--replay", help="Optional DPPO replay JSONL artifact")
    analyze.add_argument("--release-evidence", help="Optional release-gate evidence JSON artifact")
    analyze.add_argument("--smoke-bundle", help="Optional backend_smoke_readiness.json artifact")
    analyze.set_defaults(func=cmd_training_analyze)

    smoke_bundle = training_sub.add_parser(
        "smoke-bundle",
        help="Prepare DPPO/ECHO/RWML backend-smoke readiness artifacts",
        parents=[json_parent],
    )
    smoke_bundle.add_argument("--replay", required=True, help="DPPO replay JSONL artifact")
    smoke_bundle.add_argument(
        "--output-dir",
        required=True,
        help="Directory where readiness JSON, launch env, and optional script are written",
    )
    smoke_bundle.add_argument(
        "--base-model",
        required=True,
        help="Explicit operator-selected trainable base to pass to the backend smoke launcher",
    )
    smoke_bundle.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "verl", "skyrl", "tmax_open_instruct", "grpo_fallback"],
    )
    smoke_bundle.add_argument("--max-steps", type=int, default=1)
    smoke_bundle.add_argument("--n-gpus-per-node", type=int, default=1)
    smoke_bundle.add_argument("--rwml-embedding-model", default="")
    smoke_bundle.add_argument("--command-template", help="Override backend command template")
    smoke_bundle.add_argument("--disable-echo", action="store_true")
    smoke_bundle.add_argument("--disable-rwml", action="store_true")
    smoke_bundle.add_argument("--no-script", action="store_true", help="Do not write launch script")
    smoke_bundle.set_defaults(func=cmd_training_smoke_bundle)

    runcard = training_sub.add_parser(
        "runcard",
        help="Create, validate, or attach evidence to run cards",
        parents=[json_parent],
    )
    runcard_sub = runcard.add_subparsers(dest="runcard_command", required=True)

    runcard_create = runcard_sub.add_parser(
        "create",
        help="Create a run card JSON artifact",
        parents=[json_parent],
    )
    runcard_create.add_argument("--run-id", required=True)
    runcard_create.add_argument("--training-method", required=True)
    runcard_create.add_argument("--base-model", required=True)
    runcard_create.add_argument("--compute-target", required=True)
    runcard_create.add_argument("--output", required=True)
    runcard_create.add_argument("--training-plan")
    runcard_create.add_argument("--source-manifest")
    runcard_create.add_argument("--preference-pairs")
    runcard_create.add_argument("--reward-examples")
    runcard_create.add_argument("--reward-eval")
    runcard_create.add_argument("--dataset-card")
    runcard_create.add_argument("--backend")
    runcard_create.add_argument("--metrics")
    runcard_create.add_argument("--release-evidence")
    runcard_create.add_argument("--smoke-bundle")
    runcard_create.add_argument("--session-distillation-records")
    runcard_create.add_argument("--session-distillation-metrics")
    runcard_create.add_argument("--reader-model")
    runcard_create.add_argument("--confidence-threshold", type=float)
    runcard_create.add_argument("--hint-policy")
    runcard_create.add_argument("--mask-policy")
    runcard_create.add_argument("--target-token-count", type=int)
    runcard_create.add_argument(
        "--claim-tier",
        default="local_smoke",
        choices=["local_smoke", "narrow_routing", "broad_public_claim"],
    )
    runcard_create.add_argument(
        "--threshold", action="append", help="Promotion threshold key=value"
    )
    runcard_create.add_argument("--output-artifact", action="append")
    runcard_create.add_argument("--known-limitation", action="append")
    runcard_create.add_argument(
        "--decision",
        default="pending",
        choices=["pending", "hold", "promote", "reject", "route_narrowly"],
    )
    runcard_create.add_argument("--promotion", action="store_true")
    runcard_create.add_argument("--no-git", action="store_true")
    runcard_create.set_defaults(func=cmd_training_runcard_create)

    runcard_validate = runcard_sub.add_parser(
        "validate",
        help="Validate a run card JSON artifact",
        parents=[json_parent],
    )
    runcard_validate.add_argument("path")
    runcard_validate.add_argument("--promotion", action="store_true")
    runcard_validate.set_defaults(func=cmd_training_runcard_validate)

    runcard_attach = runcard_sub.add_parser(
        "attach-evidence",
        help="Attach metrics/release/smoke evidence to a run card",
        parents=[json_parent],
    )
    runcard_attach.add_argument("path")
    runcard_attach.add_argument("--metrics")
    runcard_attach.add_argument("--release-evidence")
    runcard_attach.add_argument("--preference-pairs")
    runcard_attach.add_argument("--reward-examples")
    runcard_attach.add_argument("--reward-eval")
    runcard_attach.add_argument("--smoke-bundle")
    runcard_attach.add_argument("--session-distillation-records")
    runcard_attach.add_argument("--session-distillation-metrics")
    runcard_attach.add_argument(
        "--claim-tier",
        choices=["local_smoke", "narrow_routing", "broad_public_claim"],
    )
    runcard_attach.add_argument("--output")
    runcard_attach.add_argument("--promotion", action="store_true")
    runcard_attach.set_defaults(func=cmd_training_runcard_attach_evidence)

    session_records = training_sub.add_parser(
        "session-records",
        help="Build Session Distillation records from trace files",
        parents=[json_parent],
    )
    session_records_sub = session_records.add_subparsers(
        dest="session_records_command",
        required=True,
    )
    session_records_build = session_records_sub.add_parser(
        "build",
        help="Build session_distillation_records.jsonl from a traces directory",
        parents=[json_parent],
    )
    session_records_build.add_argument("traces_dir")
    session_records_build.add_argument(
        "--out",
        default="data/session_distillation/records.jsonl",
        help="Output JSONL path (default: data/session_distillation/records.jsonl)",
    )
    session_records_build.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="Drop reader hints below this confidence (default: 0.6)",
    )
    session_records_build.add_argument(
        "--split",
        default="",
        help="Record a split label in source_metadata (e.g. train/val/heldout)",
    )
    session_records_build.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after this many records (useful for a small smoke set)",
    )
    session_records_build.set_defaults(func=cmd_training_session_records_build)

    dpo_pairs = training_sub.add_parser(
        "dpo-pairs",
        help="Validate DPO/preference pair artifacts",
        parents=[json_parent],
    )
    dpo_pairs_sub = dpo_pairs.add_subparsers(dest="dpo_pairs_command", required=True)

    dpo_pairs_validate = dpo_pairs_sub.add_parser(
        "validate",
        help="Validate a DPO/preference pair JSONL or JSON artifact",
        parents=[json_parent],
    )
    dpo_pairs_validate.add_argument("path")
    dpo_pairs_validate.add_argument(
        "--strict",
        action="store_true",
        help="Fail missing provenance, quality, split, and decontamination metadata",
    )
    dpo_pairs_validate.add_argument("--max-length-ratio", type=float, default=3.0)
    dpo_pairs_validate.set_defaults(func=cmd_training_dpo_pairs_validate)

    reward_examples = training_sub.add_parser(
        "reward-examples",
        help="Validate reward-model, ORM, or PRM example artifacts",
        parents=[json_parent],
    )
    reward_examples_sub = reward_examples.add_subparsers(
        dest="reward_examples_command",
        required=True,
    )

    reward_examples_validate = reward_examples_sub.add_parser(
        "validate",
        help="Validate a reward example JSONL or JSON artifact",
        parents=[json_parent],
    )
    reward_examples_validate.add_argument("path")
    reward_examples_validate.add_argument(
        "--strict",
        action="store_true",
        help="Fail missing reward scale, provenance, quality, split, and decontamination metadata",
    )
    reward_examples_validate.set_defaults(func=cmd_training_reward_examples_validate)

    reward_model = training_sub.add_parser(
        "reward-model",
        help="Run reward-model fixture training and smoke evidence",
        parents=[json_parent],
    )
    reward_model_sub = reward_model.add_subparsers(
        dest="reward_model_command",
        required=True,
    )

    reward_model_smoke = reward_model_sub.add_parser(
        "smoke",
        help="Train a tiny dependency-free reward scorer and write evidence artifacts",
        parents=[json_parent],
    )
    reward_model_smoke.add_argument("path", help="Reward examples JSONL or JSON artifact")
    reward_model_smoke.add_argument(
        "--output-dir",
        required=True,
        help="Directory for fixture model, predictions, metrics, and reward_eval.json",
    )
    reward_model_smoke.add_argument("--train-split", default="train")
    reward_model_smoke.add_argument("--eval-split", default="eval")
    reward_model_smoke.add_argument("--epochs", type=int, default=8)
    reward_model_smoke.add_argument("--learning-rate", type=float, default=0.5)
    reward_model_smoke.add_argument("--l2", type=float, default=0.001)
    reward_model_smoke.add_argument("--max-features", type=int, default=2048)
    reward_model_smoke.add_argument("--calibration-bins", type=int, default=10)
    reward_model_smoke.add_argument(
        "--lightweight",
        action="store_true",
        help="Use lightweight validation instead of strict serious-run validation",
    )
    reward_model_smoke.set_defaults(func=cmd_training_reward_model_smoke)

    reward_eval = training_sub.add_parser(
        "reward-eval",
        help="Evaluate reward-model predictions against reward examples",
        parents=[json_parent],
    )
    reward_eval_sub = reward_eval.add_subparsers(dest="reward_eval_command", required=True)

    reward_eval_evaluate = reward_eval_sub.add_parser(
        "evaluate",
        help="Compute reward-model heldout accuracy, calibration, bias, and leakage metrics",
        parents=[json_parent],
    )
    reward_eval_evaluate.add_argument("path")
    reward_eval_evaluate.add_argument(
        "--split",
        default="eval",
        help="Split to evaluate; use 'all' to include every record",
    )
    reward_eval_evaluate.add_argument("--calibration-bins", type=int, default=10)
    reward_eval_evaluate.add_argument("--output", help="Optional reward_eval.json output path")
    reward_eval_evaluate.set_defaults(func=cmd_training_reward_eval_evaluate)

    sources = subparsers.add_parser(
        "sources",
        help="Curated public training/evaluation source library",
        parents=[json_parent],
    )
    sources_sub = sources.add_subparsers(dest="sources_command", required=True)

    sources_list = sources_sub.add_parser(
        "list",
        help="List curated source cards",
        parents=[json_parent],
    )
    sources_list.set_defaults(func=cmd_sources_list)

    sources_inspect = sources_sub.add_parser(
        "inspect",
        help="Inspect one source card",
        parents=[json_parent],
    )
    sources_inspect.add_argument("source_id")
    sources_inspect.set_defaults(func=cmd_sources_inspect)

    sources_recommend = sources_sub.add_parser(
        "recommend",
        help="Recommend source cards for a domain and goal",
        parents=[json_parent],
    )
    sources_recommend.add_argument("--domain")
    sources_recommend.add_argument(
        "--goal",
        choices=[use.value for use in SourceUse],
        help="Training/eval goal to match against source artifacts",
    )
    sources_recommend.add_argument(
        "--include-eval-only",
        action="store_true",
        help="Include eval-only benchmark sources in recommendations",
    )
    sources_recommend.set_defaults(func=cmd_sources_recommend)

    sources_fetch = sources_sub.add_parser(
        "fetch",
        help="Fetch Hugging Face-backed source records into local JSONL",
        parents=[json_parent],
    )
    sources_fetch.add_argument("source_id")
    sources_fetch.add_argument(
        "--output-dir", required=True, help="Directory for source_records.jsonl"
    )
    sources_fetch.add_argument("--split", default="train", help="Dataset split to fetch")
    sources_fetch.add_argument("--subset", help="Optional Hugging Face dataset config/subset")
    sources_fetch.add_argument("--revision", help="Optional Hugging Face dataset revision")
    sources_fetch.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_SOURCE_FETCH_LIMIT,
        help="Maximum number of source records to fetch",
    )
    sources_fetch.add_argument(
        "--approval-reason",
        help="Required when fetching more than the default capped source record limit",
    )
    sources_fetch.add_argument(
        "--force-refresh",
        action="store_true",
        help="Ignore a matching cached source_fetch_report/source_records pair",
    )
    sources_fetch.set_defaults(func=cmd_sources_fetch)

    sources_prepare = sources_sub.add_parser(
        "prepare",
        help="Write a source manifest or convert local/fetched records into artifacts",
        parents=[json_parent],
    )
    sources_prepare.add_argument("source_id")
    sources_prepare.add_argument(
        "--goal",
        default=SourceUse.EVALUATION.value,
        choices=[use.value for use in SourceUse],
    )
    sources_prepare.add_argument("--output-dir", help="Directory for source_manifest.json")
    sources_prepare.add_argument(
        "--input",
        help="Local JSON/JSONL source records to convert into BashGym artifacts",
    )
    sources_prepare.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch Hugging Face source records before converting artifacts",
    )
    sources_prepare.add_argument("--split", default="train", help="Dataset split for --fetch")
    sources_prepare.add_argument("--subset", help="Optional Hugging Face dataset config/subset")
    sources_prepare.add_argument("--revision", help="Optional Hugging Face dataset revision")
    sources_prepare.add_argument(
        "--limit",
        type=int,
        help="Maximum number of local or fetched source records to convert",
    )
    sources_prepare.add_argument(
        "--fetch-approval-reason",
        help="Required with --fetch when fetching more than the default capped source record limit",
    )
    sources_prepare.add_argument(
        "--force-refresh",
        action="store_true",
        help="With --fetch, ignore a matching cached source_fetch_report/source_records pair",
    )
    sources_prepare.add_argument(
        "--allow-eval-only",
        action="store_true",
        help="Allow eval-only sources for a training goal and record an override warning",
    )
    sources_prepare.add_argument("--override-reason", help="Reason for eval-only override")
    sources_prepare.set_defaults(func=cmd_sources_prepare)

    compute = subparsers.add_parser(
        "compute",
        help="Local, private, and cloud GPU dry-run target helpers",
        parents=[json_parent],
    )
    compute_sub = compute.add_subparsers(dest="compute_command", required=True)

    compute_targets = compute_sub.add_parser(
        "targets",
        help="List configured compute target templates",
        parents=[json_parent],
    )
    compute_targets.set_defaults(func=cmd_compute_targets)

    compute_preflight = compute_sub.add_parser(
        "preflight",
        help="Run non-invasive compute target checks",
        parents=[json_parent],
    )
    compute_preflight.add_argument("--target", required=True)
    compute_preflight.set_defaults(func=cmd_compute_preflight)

    compute_launch = compute_sub.add_parser(
        "launch",
        help="Generate a dry-run launch plan",
        parents=[json_parent],
    )
    compute_launch.add_argument("--target", required=True)
    compute_launch.add_argument("--plan", help="Training plan/config path")
    compute_launch.add_argument("--dry-run", action="store_true", help="Required; do not execute")
    compute_launch.set_defaults(func=cmd_compute_launch)

    replay = subparsers.add_parser(
        "replay",
        help="DPPO replay helpers",
        parents=[json_parent],
    )
    replay_sub = replay.add_subparsers(dest="replay_command", required=True)
    replay_summary = replay_sub.add_parser(
        "summarize",
        help="Summarize DPPO replay JSONL",
        parents=[json_parent],
    )
    replay_summary.add_argument("path")
    replay_summary.set_defaults(func=cmd_replay_summarize)
    replay_scrub = replay_sub.add_parser(
        "scrub",
        help="Redact secrets and summarize long trace replay output",
        parents=[json_parent],
    )
    replay_scrub.add_argument("path")
    replay_scrub.add_argument("--output", help="Optional JSON/JSONL path for scrubbed payload")
    replay_scrub.add_argument("--max-output-chars", type=int, default=2000)
    replay_scrub.set_defaults(func=cmd_replay_scrub)

    serve = subparsers.add_parser(
        "serve",
        help="Start the BashGym API server",
        parents=[json_parent],
    )
    serve.add_argument("--host", help="Host to bind the server to")
    serve.add_argument("--port", type=int, help="Port to bind the server to")
    serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    serve.add_argument("--workers", type=int, help="Number of worker processes")
    serve.add_argument(
        "--log-level",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Server log level",
    )
    serve.add_argument("--env-file", help="Path to a .env file for configuration")
    serve.add_argument("server_args", nargs=argparse.REMAINDER)
    serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ApiRequestError as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        _emit(
            {"title": "BashGym API Error", "ok": False, "error": exc.as_dict()},
            as_json=bool(getattr(args, "json", False)),
        )
        return 8
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        if getattr(args, "command", None) == "campaign":
            return _campaign_error(args, exc)
        if getattr(args, "command", None) == "service" or (
            getattr(args, "command", None) == "research"
            and getattr(args, "research_command", None) == "onboard"
        ):
            return _local_runtime_error(args, exc)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
