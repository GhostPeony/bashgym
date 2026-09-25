"""Durable action queue and fenced completion transactions for campaign workers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from pydantic import Field

from bashgym.campaigns.autoresearch_evidence import (
    AutoResearchEvaluationContext,
    evaluation_context_bytes,
)
from bashgym.campaigns.contracts import (
    PUBLIC_CAMPAIGN_BLOCKER_CODES,
    ActionAttempt,
    ActionStatus,
    ArtifactOutput,
    AttemptStatus,
    BudgetEntryKind,
    BudgetLedgerEntry,
    Campaign,
    CampaignEvent,
    CampaignManifest,
    CampaignStatus,
    CodeLineageState,
    ContractModel,
    CredentialKind,
    FrozenContractModel,
    ProposalStatus,
    SealedActionResult,
    StageKind,
    StagePlan,
    StudyStatus,
    canonical_hash,
    utc_now,
)
from bashgym.campaigns.data_designer_recipe import (
    AUTORESEARCH_DATA_DESIGN_RECIPE_SCHEMA,
    AutoResearchDataDesignRecipe,
)
from bashgym.campaigns.diagnostic_actions import (
    AutoResearchDiagnosticRecipe,
    AutoResearchDiagnosticRequest,
    diagnostic_recipe_digest,
    diagnostic_request_bytes,
)
from bashgym.campaigns.evaluation import (
    DevelopmentComparison,
    RetrievalEvaluationArtifact,
)
from bashgym.campaigns.executor_adapters import default_registry
from bashgym.campaigns.lineage import (
    canonical_model_manifest_digest,
    code_mutation_kind_for_variable,
)
from bashgym.campaigns.metrics import (
    MetricSeriesValue,
    TrainingAlert,
    TrainingMetricPoint,
    detect_training_alerts,
    parse_metric_lines,
)
from bashgym.campaigns.nemo_gym_evidence import (
    NEMO_GYM_CAMPAIGN_EVIDENCE_SCHEMA,
    load_nemo_gym_campaign_evidence,
)
from bashgym.campaigns.persistence import (
    BudgetExceededError,
    CampaignPersistenceError,
    CampaignRepository,
    LeaseBusyError,
    LeaseLostError,
    LeaseRecord,
    OperationMutation,
    RecordNotFoundError,
    RevisionConflictError,
    _dt,
    _iso,
    _json,
)
from bashgym.campaigns.remote import (
    ApprovedRemoteExecutorProfile,
    RemoteObservation,
    RemoteResidentDatasetFile,
    RemoteResidentDatasetSource,
    RemoteResidentModelFile,
    RemoteResidentModelSource,
    RemoteRunIdentity,
    RemoteRunState,
    RemoteStreamCursor,
    SealedStageArtifactInput,
    SealedStageArtifactSource,
    remote_executor_config,
)
from bashgym.campaigns.result_reuse import (
    REUSABLE_STAGES,
    REUSED_FROM_ATTEMPT_KEY,
    manifest_content_digest,
    reuse_enabled,
    reused_from_attempt_id,
    stage_result_key,
)
from bashgym.campaigns.tmax_recipe import (
    TMAX_COMPOSITE_TRAINING_RECIPE_SCHEMA,
    TMaxCompositeTrainingRecipe,
)

if TYPE_CHECKING:
    from bashgym.ledger.contracts import DatasetSpec, DatasetVersionSpec


RECIPE_KIND_ALIASES: Mapping[str, str] = MappingProxyType(
    {"registered_compute": "ssh_remote", "registered_training": "ssh_remote"}
)


class ActionClaimConflictError(CampaignPersistenceError):
    code = "campaign_action_claim_conflict"


class ActionIdentityMismatchError(CampaignPersistenceError):
    code = "campaign_action_identity_mismatch"


def _recipe_script_args_for_stage(
    stage: StageKind,
    recipe: Mapping[str, Any],
) -> tuple[str, ...]:
    """Render a typed recipe ABI or validate the legacy bounded argument list."""

    schema_version = recipe.get("schema_version")
    if schema_version == AUTORESEARCH_DATA_DESIGN_RECIPE_SCHEMA:
        if stage != StageKind.DATA_BUILD:
            raise CampaignPersistenceError("campaign_data_design_recipe_stage_invalid")
        try:
            return AutoResearchDataDesignRecipe.model_validate(recipe).script_args()
        except ValueError as exc:
            raise CampaignPersistenceError("campaign_data_design_recipe_invalid") from exc
    if schema_version == TMAX_COMPOSITE_TRAINING_RECIPE_SCHEMA:
        try:
            return TMaxCompositeTrainingRecipe.model_validate(recipe).script_args()
        except ValueError as exc:
            raise CampaignPersistenceError("campaign_tmax_recipe_invalid") from exc
    raw_recipe_script_args = recipe.get("script_args", ())
    if not isinstance(raw_recipe_script_args, (list, tuple)) or not all(
        isinstance(argument, str) for argument in raw_recipe_script_args
    ):
        raise CampaignPersistenceError("campaign_recipe_script_args_invalid")
    return tuple(raw_recipe_script_args)


def _settlement_actual_cost(
    *, unit: str, reservation_amount: float, manifest: SealedActionResult
) -> float:
    """Charge measured usage; a completed seal with none charges its reservation."""

    if reused_from_attempt_id(manifest) is not None:
        return 0.0
    measured = tuple(item for item in manifest.resource_usage if item.confidence == "measured")
    direct = sum(item.amount for item in measured if item.unit == unit)
    if unit == "gpu_hours":
        direct += sum(item.amount / 3600 for item in measured if item.unit == "wall_clock_seconds")
    if direct <= 0 or not math.isfinite(direct):
        return 0.0 if manifest.outcome != "completed" else float(reservation_amount)
    return min(float(reservation_amount), direct)


class ActionSpec(ContractModel):
    """Immutable logical stage input scheduled under the global leader fence."""

    schema_version: str = "campaign_action_spec.v1"
    workspace_id: str
    campaign_id: str
    study_id: str
    stage_index: int = Field(ge=0)
    stage: StageKind
    input_contract: dict[str, Any]
    candidate_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_revision: int = Field(ge=1)
    budget_unit: str
    budget_reservation: float = Field(gt=0)
    executor_kind: str = "fake"
    executor_config: dict[str, Any] = Field(default_factory=dict)
    fake_steps: int = Field(default=8, ge=2, le=10000)
    result_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    def model_post_init(self, __context: Any) -> None:
        registry = __context.get("executor_registry") if isinstance(__context, dict) else None
        registry = registry or default_registry()
        if not registry.is_registered(self.executor_kind):
            raise ValueError("campaign_executor_kind_not_registered")
        if self.stage not in registry.allowed_stages(self.executor_kind):
            raise ValueError(
                f"executor {self.executor_kind} is restricted to its registered stages"
            )

    @property
    def input_digest(self) -> str:
        return canonical_hash(
            {
                "stage": self.stage.value,
                "input_contract": self.input_contract,
                "candidate_digest": self.candidate_digest,
                "manifest_revision": self.manifest_revision,
                "executor_kind": self.executor_kind,
                "executor_config": self.executor_config,
            }
        )

    @property
    def action_key(self) -> str:
        return canonical_hash(self.model_dump(mode="json", exclude={"result_key"}))


@dataclass(frozen=True)
class RuntimeCompletion:
    attempt: ActionAttempt
    campaign_version: int
    event: CampaignEvent
    replayed: bool = False


@dataclass(frozen=True)
class ReusableCompletion:
    attempt: ActionAttempt
    manifest: SealedActionResult
    artifact_metadata_by_path: dict[str, dict[str, Any]]


class RemoteRunRecord(FrozenContractModel):
    schema_version: str = "campaign_remote_run_record.v1"
    workspace_id: str
    attempt_id: str
    claim_generation: int = Field(ge=1)
    identity: RemoteRunIdentity
    state: RemoteRunState
    metric_cursor: RemoteStreamCursor = Field(default_factory=RemoteStreamCursor)
    log_cursor: RemoteStreamCursor = Field(default_factory=RemoteStreamCursor)
    last_observation: RemoteObservation | None = None
    created_at: datetime
    updated_at: datetime


class CampaignArtifactRecord(FrozenContractModel):
    schema_version: str = "campaign_artifact_record.v1"
    workspace_id: str
    campaign_id: str
    artifact_id: str
    producer_action_id: str | None = None
    uri: str
    sha256: str
    size_bytes: int = Field(ge=0)
    schema_name: str
    sealed: bool
    valid: bool
    metadata: dict[str, Any]
    created_at: datetime


_ARTIFACT_CURSOR_PREFIX = "a1."
_REUSE_CHAIN_LIMIT = 64
_REUSE_SOURCE_JSON_PATH = f"$.remote_process_identity.{REUSED_FROM_ATTEMPT_KEY}"
_REUSABLE_STAGE_VALUES = tuple(sorted(stage.value for stage in REUSABLE_STAGES))


def _encode_artifact_cursor(sequence: int) -> str:
    payload = base64.urlsafe_b64encode(sequence.to_bytes(8, "big")).decode("ascii")
    return f"{_ARTIFACT_CURSOR_PREFIX}{payload.rstrip('=')}"


def _decode_artifact_cursor(cursor: str) -> int:
    if not cursor.startswith(_ARTIFACT_CURSOR_PREFIX):
        raise ValueError("invalid artifact continuation cursor")
    payload = cursor.removeprefix(_ARTIFACT_CURSOR_PREFIX)
    try:
        raw = base64.b64decode(f"{payload}=", altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid artifact continuation cursor") from exc
    if len(raw) != 8:
        raise ValueError("invalid artifact continuation cursor")
    sequence = int.from_bytes(raw, "big")
    if sequence < 1:
        raise ValueError("invalid artifact continuation cursor")
    return sequence


def _study_status_for_stage(stage: StageKind) -> StudyStatus:
    return {
        StageKind.DATA_BUILD: StudyStatus.DATA_BUILDING,
        StageKind.CONTRACT_EVALUATION: StudyStatus.CONTRACT_EVALUATING,
        StageKind.SMOKE_TRAINING: StudyStatus.SMOKE_TRAINING,
        StageKind.FULL_TRAINING: StudyStatus.FULL_TRAINING,
        StageKind.DEVELOPMENT_EVALUATION: StudyStatus.DEVELOPMENT_EVALUATING,
        StageKind.COMPARISON: StudyStatus.COMPARING,
        StageKind.RECIPE_LOCK: StudyStatus.RECIPE_LOCKED,
        StageKind.PROTECTED_EVALUATION: StudyStatus.PROTECTED_EVALUATING,
        StageKind.PROMOTION: StudyStatus.PROMOTION_DECIDING,
    }[stage]


def _sealed_reference(value: Path | str) -> str:
    return str(value)


def _artifact_reference(sealed: Path | str, relative_path: str) -> str:
    reference = _sealed_reference(sealed)
    schemes = (
        ("bashgym-remote-seal://", "bashgym-remote-artifact://"),
        ("bashgym-controller-state://", "bashgym-controller-artifact://"),
    )
    for prefix, artifact_prefix in schemes:
        if reference.startswith(prefix):
            return (
                artifact_prefix + reference.removeprefix(prefix).rstrip("/") + "/" + relative_path
            )
    return str(Path(reference) / relative_path)


class CampaignRuntimeRepository(CampaignRepository):
    """Campaign repository extension used only by the resident controller."""

    @staticmethod
    def _require_leader(connection: sqlite3.Connection, leader: LeaseRecord, now: datetime) -> None:
        row = connection.execute(
            """
            SELECT 1 FROM campaign_scheduler_leases
            WHERE lease_key = ? AND owner_id = ? AND generation = ? AND expires_at > ?
            """,
            (leader.lease_key, leader.owner_id, leader.generation, _iso(now)),
        ).fetchone()
        if row is None:
            raise LeaseLostError(LeaseLostError.code)

    @staticmethod
    def _attempt_from_row(row: sqlite3.Row) -> ActionAttempt:
        return ActionAttempt(
            attempt_id=row["attempt_id"],
            workspace_id=row["workspace_id"],
            campaign_id=row["campaign_id"],
            study_id=row["study_id"],
            action_id=row["action_id"],
            attempt_number=row["attempt_number"],
            claim_generation=row["claim_generation"],
            status=row["attempt_status"],
            input_digest=row["input_digest"],
            candidate_digest=row["candidate_digest"],
            manifest_revision=row["manifest_revision"],
            stage=row["stage_kind"],
            stage_index=row["stage_index"],
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            heartbeat_at=row["heartbeat_at"],
            executor=json.loads(row["executor_json"]),
            sealed_result_uri=row["sealed_result_uri"],
            result_key=row["result_key"],
            created_at=row["attempt_created_at"],
            updated_at=row["attempt_updated_at"],
        )

    @staticmethod
    def _attempt_select() -> str:
        return """
            SELECT a.workspace_id, a.campaign_id, a.study_id, a.action_id,
                   a.stage_index, a.stage_kind, a.input_digest, a.candidate_digest,
                   a.manifest_revision, a.sealed_result_uri, a.result_key,
                   t.attempt_id, t.attempt_number, t.claim_generation,
                   t.status AS attempt_status, t.lease_owner, t.lease_expires_at,
                   t.heartbeat_at, t.executor_json,
                   t.created_at AS attempt_created_at, t.updated_at AS attempt_updated_at
            FROM campaign_actions a
            JOIN campaign_attempts t
              ON t.workspace_id = a.workspace_id AND t.action_id = a.action_id
        """

    def get_attempt(self, workspace_id: str, attempt_id: str) -> ActionAttempt:
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (workspace_id, attempt_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("campaign attempt not found")
        return self._attempt_from_row(row)

    def get_attempt_result_manifest(self, workspace_id: str, attempt_id: str) -> SealedActionResult:
        """Return the normalized result manifest committed after seal verification."""

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT result_json FROM campaign_attempts
                WHERE workspace_id = ? AND attempt_id = ?
                """,
                (workspace_id, attempt_id),
            ).fetchone()
        if row is None or not row["result_json"]:
            raise RecordNotFoundError("campaign attempt result not found")
        try:
            return SealedActionResult.model_validate_json(row["result_json"])
        except ValueError as exc:
            raise CampaignPersistenceError("campaign_attempt_result_invalid") from exc

    def list_attempts(self, workspace_id: str, campaign_id: str) -> tuple[ActionAttempt, ...]:
        self._require_initialized()
        with self._connection() as connection:
            rows = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.campaign_id = ?
                ORDER BY t.created_at, t.attempt_id
                """,
                (workspace_id, campaign_id),
            ).fetchall()
        return tuple(self._attempt_from_row(row) for row in rows)

    def next_controller_campaign(
        self,
        *,
        excluded_campaign_keys: frozenset[tuple[str, str]] = frozenset(),
    ) -> Campaign | None:
        """Return one deterministic active aggregate that can make controller progress."""

        self._require_initialized()
        exclusions = tuple(sorted(excluded_campaign_keys))
        if len(exclusions) > 64:
            raise CampaignPersistenceError("campaign_controller_exclusion_limit_exceeded")
        exclusion_sql = "".join(
            " AND NOT (c.workspace_id = ? AND c.campaign_id = ?)" for _item in exclusions
        )
        parameters: list[str] = [
            CampaignStatus.ACTIVE.value,
            ProposalStatus.SUBMITTED.value,
        ]
        for workspace_id, campaign_id in exclusions:
            parameters.extend((workspace_id, campaign_id))
        with self._connection() as connection:
            row = connection.execute(
                f"""
                SELECT c.* FROM campaigns c
                WHERE c.status = ? AND c.active_action_id IS NULL
                  AND (
                    c.active_study_id IS NOT NULL
                    OR EXISTS (
                        SELECT 1 FROM campaign_proposals p
                        WHERE p.workspace_id = c.workspace_id
                          AND p.campaign_id = c.campaign_id
                          AND p.status = ?
                    )
                  )
                  {exclusion_sql}
                ORDER BY c.updated_at, c.workspace_id, c.campaign_id
                LIMIT 1
                """,
                parameters,
            ).fetchone()
        return self._campaign_from_row(row) if row is not None else None

    def next_action_spec(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        *,
        executor_profiles: Mapping[tuple[str, str], ApprovedRemoteExecutorProfile] | None = None,
    ) -> ActionSpec:
        """Build a safe controller action from immutable study/manifest evidence.

        Actor-authored recipes may influence bounded fake-run steps and reservations,
        but never supply executable commands or remote process configuration. Live
        executors remain registered server-side by the approved compute profile.
        """

        self._require_initialized()
        with self._connection() as connection:
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (workspace_id, campaign_id),
            ).fetchone()
            study_row = connection.execute(
                """
                SELECT * FROM campaign_studies
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (workspace_id, campaign_id, study_id),
            ).fetchone()
            if campaign_row is None or study_row is None:
                raise RecordNotFoundError("campaign study not found")
            campaign = self._campaign_from_row(campaign_row)
            study = self._study_from_row(study_row)
            plan = study.stage_plan
            if study.current_stage_index >= len(plan.items):
                raise CampaignPersistenceError("campaign_stage_cursor_exhausted")
            item = plan.items[study.current_stage_index]
            proposal_row = connection.execute(
                """
                SELECT proposal_json FROM campaign_proposals
                WHERE workspace_id = ? AND campaign_id = ? AND proposal_id = ?
                """,
                (workspace_id, campaign_id, study.proposal_id),
            ).fetchone()
            control_role = None
            if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'autoresearch_proposal_controls'"
            ).fetchone():
                control_row = connection.execute(
                    """
                    SELECT role FROM autoresearch_proposal_controls
                    WHERE workspace_id = ? AND campaign_id = ? AND proposal_id = ?
                    """,
                    (workspace_id, campaign_id, study.proposal_id),
                ).fetchone()
                control_role = control_row["role"] if control_row is not None else None
            lineage_row = connection.execute(
                """
                SELECT * FROM campaign_code_lineages
                WHERE workspace_id = ? AND campaign_id = ? AND proposal_id = ?
                """,
                (workspace_id, campaign_id, study.proposal_id),
            ).fetchone()
            manifest_row = connection.execute(
                """
                SELECT manifest_json FROM campaign_manifest_revisions
                WHERE workspace_id = ? AND campaign_id = ? AND revision = ?
                """,
                (workspace_id, campaign_id, campaign.manifest_revision),
            ).fetchone()
        proposal = json.loads(proposal_row["proposal_json"])
        manifest = CampaignManifest.model_validate_json(manifest_row["manifest_json"])
        required_lineage_kind = code_mutation_kind_for_variable(
            str(proposal.get("primary_variable", ""))
        )
        code_lineage = None
        if lineage_row is not None:
            code_lineage = self._code_lineage_from_row(lineage_row)
            if code_lineage.state != CodeLineageState.CAPTURED:
                raise CampaignPersistenceError("campaign_code_lineage_not_captured")
        if required_lineage_kind is not None:
            if code_lineage is None:
                raise CampaignPersistenceError("campaign_code_lineage_not_registered")
            if code_lineage.mutation_kind != required_lineage_kind:
                raise CampaignPersistenceError("campaign_code_lineage_mutation_kind_mismatch")
        if item.stage == StageKind.DATA_BUILD:
            recipe = dict(proposal["dataset_recipe"])
        elif item.stage in {StageKind.SMOKE_TRAINING, StageKind.FULL_TRAINING}:
            recipe = dict(proposal["training_recipe"])
        else:
            recipe = dict(proposal["evaluation_recipe"])
        runtime = recipe.get("runtime", {})
        if not isinstance(runtime, dict):
            raise CampaignPersistenceError("campaign_recipe_runtime_invalid")
        executor_kind = runtime.get("executor_kind", "fake")
        runtime_kind = RECIPE_KIND_ALIASES.get(executor_kind, executor_kind)
        registry = default_registry()
        if not registry.is_registered(runtime_kind):
            raise CampaignPersistenceError("campaign_executor_kind_not_registered")
        if item.stage not in registry.allowed_stages(runtime_kind):
            raise CampaignPersistenceError("campaign_remote_stage_not_allowed")
        executor_config: dict[str, Any] = {}
        if runtime_kind == "ssh_remote":
            profile_key = (
                manifest.compute_profile_id,
                campaign.target_model.target_contract_key,
            )
            profile = (executor_profiles or {}).get(profile_key)
            if profile is None:
                raise CampaignPersistenceError("campaign_remote_profile_unavailable")
            target_model_digest = canonical_hash(campaign.target_model.model_dump(mode="json"))
            if profile.target_model_digest != target_model_digest:
                raise CampaignPersistenceError("campaign_remote_target_model_mismatch")
            try:
                configured_stage = profile.stage_profile(item.stage)
            except KeyError as exc:
                raise CampaignPersistenceError("campaign_remote_profile_material_invalid") from exc
            if code_lineage is not None:
                binding = configured_stage.code_lineage_binding
                if binding is None:
                    raise CampaignPersistenceError(
                        "campaign_code_lineage_execution_binding_required"
                    )
                if (
                    binding.source_repository_profile_id
                    != code_lineage.source_repository_profile_id
                ):
                    raise CampaignPersistenceError(
                        "campaign_code_lineage_execution_binding_mismatch"
                    )
            recipe_script_args = _recipe_script_args_for_stage(item.stage, recipe)
            diagnostic_recipe = None
            if item.stage == StageKind.CONTRACT_EVALUATION:
                try:
                    diagnostic_recipe = AutoResearchDiagnosticRecipe.model_validate(
                        {key: value for key, value in recipe.items() if key != "runtime"}
                    )
                except ValueError as exc:
                    raise CampaignPersistenceError("campaign_diagnostic_recipe_invalid") from exc
                recipe_digest = diagnostic_recipe_digest(diagnostic_recipe)
            else:
                recipe_digest = canonical_hash(
                    {
                        "stage_recipe": recipe,
                        "profile_digest": profile.profile_digest,
                        "stage": item.stage.value,
                        "code_lineage_record_digest": (
                            code_lineage.record_digest if code_lineage is not None else None
                        ),
                    }
                )
            try:
                sealed_stage_inputs: tuple[SealedStageArtifactInput, ...] = ()
                source_training = None
                remote_resident_model = None
                remote_resident_dataset = None
                evaluation_suite = None
                dataset_version = None
                evaluate_registered_base_model = False
                if item.stage == StageKind.DEVELOPMENT_EVALUATION:
                    evaluation_plan = manifest.evaluation_plan
                    project_id = evaluation_plan.get("ledger_project_id")
                    suite_id = evaluation_plan.get("evaluation_suite_id")
                    dataset_id = evaluation_plan.get("dataset_binding_id")
                    if not all(
                        isinstance(value, str) and value
                        for value in (
                            project_id,
                            suite_id,
                            dataset_id,
                        )
                    ):
                        raise CampaignPersistenceError("campaign_remote_profile_material_invalid")
                    evaluation_suite = self.get_evaluation_suite_spec(
                        workspace_id, project_id, suite_id
                    )
                    dataset_version = self.get_dataset_version_spec(
                        workspace_id, project_id, dataset_id
                    )
                    evaluate_registered_base_model = control_role == "baseline"
                    if not evaluate_registered_base_model:
                        try:
                            remote_resident_model = self.remote_resident_full_training_source(
                                workspace_id,
                                campaign_id,
                                study_id,
                                study.current_stage_index,
                            )
                        except CampaignPersistenceError:
                            source_training, sealed_stage_inputs = (
                                self.sealed_full_training_launch_inputs(
                                    workspace_id,
                                    campaign_id,
                                    study_id,
                                    study.current_stage_index,
                                )
                            )
                if (
                    item.stage == StageKind.FULL_TRAINING
                    and study.current_stage_index > 0
                    and plan.items[study.current_stage_index - 1].stage == StageKind.DATA_BUILD
                ):
                    remote_resident_dataset = self.remote_resident_data_build_source(
                        workspace_id,
                        campaign_id,
                        study_id,
                        study.current_stage_index,
                    )
                if item.stage == StageKind.FULL_TRAINING:
                    remote_resident_model = self.remote_resident_training_parent_source(
                        workspace_id,
                        campaign_id,
                        study_id,
                    )
                executor_config = remote_executor_config(
                    profile,
                    item.stage,
                    recipe_digest=recipe_digest,
                    recipe_script_args=recipe_script_args,
                    code_lineage=code_lineage,
                    sealed_stage_artifact_inputs=sealed_stage_inputs,
                    evaluation_suite=evaluation_suite,
                    dataset_version=dataset_version,
                    source_training=source_training,
                    remote_resident_model=remote_resident_model,
                    remote_resident_dataset=remote_resident_dataset,
                    bind_registered_training_base=(
                        item.stage == StageKind.FULL_TRAINING and remote_resident_model is None
                    ),
                    evaluate_registered_base_model=evaluate_registered_base_model,
                    diagnostic_recipe=diagnostic_recipe,
                    approved_data_scopes=frozenset(manifest.approved_data_scopes),
                )
                if diagnostic_recipe is not None:
                    executor_config["diagnostic_proposal_id"] = study.proposal_id
                    from bashgym.campaigns.first_party_diagnostic_runner import (
                        diagnostic_input_binding_from_executor,
                    )

                    binding = diagnostic_input_binding_from_executor(executor_config)
                    if binding is not None:
                        self.validate_diagnostic_parent_binding(
                            workspace_id, campaign_id, study.proposal_id, binding
                        )
                        executor_config["diagnostic_input_binding"] = binding
            except (KeyError, OSError, ValueError) as exc:
                raise CampaignPersistenceError("campaign_remote_profile_material_invalid") from exc
            budget_unit = configured_stage.budget_unit
            reservation = configured_stage.budget_reservation
        elif runtime_kind == "fake":
            budget_unit = str(
                runtime.get(
                    "budget_unit",
                    (
                        "gpu_hours"
                        if "gpu_hours" in manifest.budget_limits
                        else sorted(manifest.budget_limits)[0]
                    ),
                )
            )
            reservation = float(runtime.get("budget_reservation", 0.01))
        else:
            raise CampaignPersistenceError("campaign_executor_kind_not_materializable")
        if budget_unit not in manifest.budget_limits:
            raise CampaignPersistenceError("campaign_budget_unit_not_approved")
        result_key: str | None = None
        if reuse_enabled(
            stage=item.stage,
            executor_kind=runtime_kind,
            runtime=runtime,
            registry=registry,
        ):
            upstream_outputs: list[tuple[str, str, str]] = []
            resolvable = True
            for consumed in plan.consumed_stages(study.current_stage_index):
                outputs = self.completed_stage_outputs(
                    workspace_id, campaign_id, study_id, consumed
                )
                if outputs is None:
                    resolvable = False
                    break
                upstream_outputs.extend(
                    (consumed.value, output.path, output.sha256) for output in outputs
                )
            if resolvable:
                stage_recipe_digest = (
                    executor_config["recipe_digest"]
                    if "recipe_digest" in executor_config
                    else canonical_hash({"stage_recipe": recipe, "stage": item.stage.value})
                )
                result_key = stage_result_key(
                    stage=item.stage,
                    executor_kind=runtime_kind,
                    manifest_content_digest=manifest_content_digest(manifest),
                    stage_input=item.input_contract,
                    recipe_digest=stage_recipe_digest,
                    executor_config=executor_config,
                    upstream_outputs=tuple(upstream_outputs),
                )
        fake_steps = int(runtime.get("fake_steps", 8))
        input_contract = {
            "stage_input": item.input_contract,
            "dataset_recipe_digest": canonical_hash(proposal["dataset_recipe"]),
            "training_recipe_digest": canonical_hash(proposal["training_recipe"]),
            "evaluation_recipe_digest": canonical_hash(proposal["evaluation_recipe"]),
        }
        if code_lineage is not None:
            input_contract["code_lineage"] = {
                "lineage_id": code_lineage.lineage_id,
                "record_digest": code_lineage.record_digest,
                "mutation_kind": code_lineage.mutation_kind.value,
                "source_repository_profile_id": (code_lineage.source_repository_profile_id),
                "base_commit": code_lineage.base_commit,
                "commit_sha": code_lineage.commit_sha,
                "patch_sha256": code_lineage.patch_sha256,
                "changed_paths": list(code_lineage.changed_paths),
            }
        if "evaluation_binding" in executor_config:
            input_contract["evaluation_binding"] = executor_config["evaluation_binding"]
            input_contract["model_manifest_digest"] = executor_config["evaluated_model_digest"]
        if "diagnostic_recipe" in executor_config:
            input_contract["diagnostic_recipe_digest"] = executor_config["recipe_digest"]
        if "remote_resident_dataset" in executor_config:
            source = executor_config["remote_resident_dataset"]
            input_contract["training_dataset"] = {
                "dataset_id": source["dataset_id"],
                "dataset_version_id": source["dataset_version_id"],
                "content_digest": source["content_digest"],
                "producer_attempt_id": source["attempt_id"],
            }
        return ActionSpec(
            workspace_id=workspace_id,
            campaign_id=campaign_id,
            study_id=study_id,
            stage_index=study.current_stage_index,
            stage=item.stage,
            input_contract=input_contract,
            candidate_digest=study.candidate_digest,
            manifest_revision=campaign.manifest_revision,
            budget_unit=budget_unit,
            budget_reservation=reservation,
            executor_kind=runtime_kind,
            executor_config=executor_config,
            fake_steps=fake_steps,
            result_key=result_key,
        )

    def record_controller_blocker_under_leader(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        leader: LeaseRecord,
        *,
        code: str,
        now: datetime | None = None,
    ) -> bool:
        """Append one bounded blocker event without reserving budget or scheduling."""

        self._require_initialized()
        if code not in PUBLIC_CAMPAIGN_BLOCKER_CODES:
            code = "campaign_controller_action_blocked"
        observed_at = now or utc_now()
        with self._connection(immediate=True) as connection:
            self._require_leader(connection, leader, observed_at)
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (workspace_id, campaign_id),
            ).fetchone()
            study_row = connection.execute(
                """
                SELECT current_stage_index, stage_plan_json
                FROM campaign_studies
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (workspace_id, campaign_id, study_id),
            ).fetchone()
            if campaign_row is None or study_row is None:
                raise RecordNotFoundError("campaign study not found")
            campaign = self._campaign_from_row(campaign_row)
            plan = StagePlan.model_validate_json(study_row["stage_plan_json"])
            cursor = int(study_row["current_stage_index"])
            stage = plan.items[cursor].stage.value if cursor < len(plan.items) else "exhausted"
            event_seed = canonical_hash(
                {
                    "workspace_id": workspace_id,
                    "campaign_id": campaign_id,
                    "study_id": study_id,
                    "manifest_revision": campaign.manifest_revision,
                    "stage_index": cursor,
                    "stage": stage,
                    "code": code,
                }
            )
            event_id = f"evt-{event_seed[:24]}"
            exists = connection.execute(
                "SELECT 1 FROM campaign_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if exists is not None:
                return False
            event = CampaignEvent(
                event_id=event_id,
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                sequence=self._next_event_sequence(connection, workspace_id, campaign_id),
                aggregate_version=campaign.version,
                event_type="campaign:action-blocked",
                payload={
                    "study_id": study_id,
                    "stage_index": cursor,
                    "stage": stage,
                    "code": code,
                },
                actor_id="campaign-controller",
                credential_kind=CredentialKind.CONTROLLER,
                correlation_id=f"controller-blocked-{event_seed[:16]}",
                idempotency_key=f"controller-blocked-{event_seed[:24]}",
                created_at=observed_at,
            )
            self._insert_event(connection, event)
        return True

    def skip_not_applicable_stages_under_leader(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        leader: LeaseRecord,
        *,
        expected_campaign_version: int,
        now: datetime | None = None,
    ) -> bool:
        """Advance consecutive policy-marked stages without creating an action."""

        self._require_initialized()
        skipped_at = now or utc_now()
        with self._connection(immediate=True) as connection:
            self._require_leader(connection, leader, skipped_at)
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (workspace_id, campaign_id),
            ).fetchone()
            study_row = connection.execute(
                """
                SELECT * FROM campaign_studies
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (workspace_id, campaign_id, study_id),
            ).fetchone()
            if campaign_row is None or study_row is None:
                raise RecordNotFoundError("campaign study not found")
            campaign = self._campaign_from_row(campaign_row)
            if campaign.version != expected_campaign_version:
                raise RevisionConflictError(expected_campaign_version, campaign.version)
            if (
                campaign.status != CampaignStatus.ACTIVE
                or campaign.active_study_id != study_id
                or campaign.active_action_id is not None
            ):
                raise CampaignPersistenceError("campaign_not_schedulable")
            plan = StagePlan.model_validate_json(study_row["stage_plan_json"])
            cursor = int(study_row["current_stage_index"])
            skipped: list[dict[str, Any]] = []
            while cursor < len(plan.items):
                item = plan.items[cursor]
                if item.disposition.value == "required":
                    break
                skipped.append({"stage_index": cursor, "stage": item.stage.value})
                cursor += 1
            if not skipped:
                return False
            finished = cursor >= len(plan.items)
            next_status = (
                StudyStatus.COMPLETED
                if finished
                else _study_status_for_stage(plan.items[cursor].stage)
            )
            connection.execute(
                """
                UPDATE campaign_studies SET status = ?, current_stage_index = ?,
                    version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (
                    next_status.value,
                    cursor,
                    _iso(skipped_at),
                    workspace_id,
                    campaign_id,
                    study_id,
                ),
            )
            updated = connection.execute(
                """
                UPDATE campaigns SET active_study_id = ?, version = version + 1,
                    updated_at = ?
                WHERE workspace_id = ? AND campaign_id = ? AND version = ?
                """,
                (
                    None if finished else study_id,
                    _iso(skipped_at),
                    workspace_id,
                    campaign_id,
                    expected_campaign_version,
                ),
            )
            if updated.rowcount != 1:
                raise RevisionConflictError(expected_campaign_version, campaign.version)
            event_seed = canonical_hash(
                {
                    "campaign_id": campaign_id,
                    "study_id": study_id,
                    "campaign_version": campaign.version + 1,
                    "skipped": skipped,
                }
            )
            event = CampaignEvent(
                event_id=f"evt-{event_seed[:24]}",
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                sequence=self._next_event_sequence(connection, workspace_id, campaign_id),
                aggregate_version=campaign.version + 1,
                event_type="campaign:stages-skipped",
                payload={
                    "study_id": study_id,
                    "skipped": skipped,
                    "next_stage_index": cursor,
                    "study_completed": finished,
                },
                actor_id="campaign-controller",
                credential_kind=CredentialKind.CONTROLLER,
                correlation_id=f"controller-skip-v{campaign.version}",
                idempotency_key=f"controller-skip-{event_seed[:24]}",
                created_at=skipped_at,
            )
            self._insert_event(connection, event)
        return True

    @staticmethod
    def _remote_run_from_row(row: sqlite3.Row) -> RemoteRunRecord:
        return RemoteRunRecord(
            workspace_id=row["workspace_id"],
            attempt_id=row["attempt_id"],
            claim_generation=row["claim_generation"],
            identity=RemoteRunIdentity.model_validate_json(row["identity_json"]),
            state=row["state"],
            metric_cursor=RemoteStreamCursor.model_validate_json(row["metric_cursor_json"]),
            log_cursor=RemoteStreamCursor.model_validate_json(row["log_cursor_json"]),
            last_observation=(
                RemoteObservation.model_validate_json(row["last_observation_json"])
                if row["last_observation_json"]
                else None
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_remote_run(self, workspace_id: str, attempt_id: str) -> RemoteRunRecord | None:
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM campaign_remote_runs WHERE workspace_id = ? AND attempt_id = ?",
                (workspace_id, attempt_id),
            ).fetchone()
        return self._remote_run_from_row(row) if row is not None else None

    def retry_action(
        self,
        workspace_id: str,
        campaign_id: str,
        action_id: str,
        *,
        expected_version: int,
        actor_id: str,
        credential_kind: CredentialKind,
        correlation_id: str,
        idempotency_key: str,
    ) -> OperationMutation:
        """Schedule one new attempt for a terminal failed action under the same hashes."""

        self._require_initialized()
        mutation_kind = "campaign.action.retry"
        request_hash = canonical_hash(
            {
                "workspace_id": workspace_id,
                "campaign_id": campaign_id,
                "action_id": action_id,
                "expected_version": expected_version,
            }
        )
        retryable = {
            ActionStatus.FAILED.value,
            ActionStatus.CANCELLED.value,
            ActionStatus.FORCE_STOPPED.value,
        }
        with self._connection(immediate=True) as connection:
            replay = self._replay_operation(
                connection,
                workspace_id=workspace_id,
                actor_id=actor_id,
                mutation_kind=mutation_kind,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
            )
            if replay is not None:
                return replay
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (workspace_id, campaign_id),
            ).fetchone()
            if campaign_row is None:
                raise RecordNotFoundError("campaign not found")
            campaign = self._campaign_from_row(campaign_row)
            if campaign.version != expected_version:
                raise RevisionConflictError(expected_version, campaign.version)
            if campaign.status != CampaignStatus.ACTIVE or campaign.active_action_id is not None:
                raise ActionClaimConflictError("campaign_action_not_retryable")
            action = connection.execute(
                """
                SELECT * FROM campaign_actions
                WHERE workspace_id = ? AND campaign_id = ? AND action_id = ?
                """,
                (workspace_id, campaign_id, action_id),
            ).fetchone()
            if action is None:
                raise RecordNotFoundError("campaign action not found")
            if action["status"] not in retryable:
                raise ActionClaimConflictError("campaign_action_not_retryable")
            latest = connection.execute(
                """
                SELECT * FROM campaign_attempts
                WHERE workspace_id = ? AND action_id = ?
                ORDER BY attempt_number DESC LIMIT 1
                """,
                (workspace_id, action_id),
            ).fetchone()
            attempt_number = int(latest["attempt_number"]) + 1
            reservation = json.loads(action["reservation_json"])
            manifest_row = connection.execute(
                """
                SELECT manifest_json FROM campaign_manifest_revisions
                WHERE workspace_id = ? AND campaign_id = ? AND revision = ?
                """,
                (workspace_id, campaign_id, int(action["manifest_revision"])),
            ).fetchone()
            manifest = CampaignManifest.model_validate_json(manifest_row["manifest_json"])
            unit = str(reservation["unit"])
            amount = float(reservation["amount"])
            totals = connection.execute(
                """
                SELECT COALESCE(SUM(reserved_delta), 0) AS reserved,
                       COALESCE(SUM(actual_delta), 0) AS actual,
                       COALESCE(SUM(limit_delta), 0) AS limit_delta
                FROM campaign_budget_ledger
                WHERE workspace_id = ? AND campaign_id = ? AND unit = ?
                """,
                (workspace_id, campaign_id, unit),
            ).fetchone()
            effective_limit = float(manifest.budget_limits[unit]) + float(totals["limit_delta"])
            if float(totals["reserved"]) + float(totals["actual"]) + amount > effective_limit:
                raise BudgetExceededError(BudgetExceededError.code)
            scheduled_at = utc_now()
            attempt_id = f"attempt-{hashlib.sha256(f'{action_id}:{attempt_number}'.encode()).hexdigest()[:24]}-{attempt_number}"
            retry_executor = self._attempt_bound_executor_contract(
                json.loads(latest["executor_json"]),
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                study_id=action["study_id"],
                action_id=action_id,
                attempt_id=attempt_id,
                candidate_digest=action["candidate_digest"],
            )
            connection.execute(
                """
                INSERT INTO campaign_budget_ledger(
                    workspace_id, campaign_id, entry_id, unit, entry_kind,
                    reserved_delta, actual_delta, limit_delta, action_id,
                    evidence_json, actor_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    campaign_id,
                    f"budget-reserve-{action_id}-attempt-{attempt_number}",
                    unit,
                    BudgetEntryKind.RESERVE.value,
                    amount,
                    action_id,
                    _json({"attempt_id": attempt_id, "retry": True}),
                    actor_id,
                    _iso(scheduled_at),
                ),
            )
            connection.execute(
                """
                INSERT INTO campaign_attempts(
                    workspace_id, action_id, attempt_id, attempt_number,
                    claim_generation, status, executor_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    action_id,
                    attempt_id,
                    attempt_number,
                    AttemptStatus.SCHEDULED.value,
                    _json(retry_executor),
                    _iso(scheduled_at),
                    _iso(scheduled_at),
                ),
            )
            connection.execute(
                """
                UPDATE campaign_actions SET status = ?, sealed_result_uri = NULL,
                    version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND action_id = ?
                """,
                (ActionStatus.SCHEDULED.value, _iso(scheduled_at), workspace_id, action_id),
            )
            connection.execute(
                """
                UPDATE campaign_studies SET status = ?, version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND study_id = ?
                """,
                (
                    _study_status_for_stage(StageKind(action["stage_kind"])).value,
                    _iso(scheduled_at),
                    workspace_id,
                    action["study_id"],
                ),
            )
            updated = campaign.model_copy(
                update={
                    "active_study_id": str(action["study_id"]),
                    "active_action_id": action_id,
                    "version": campaign.version + 1,
                    "updated_at": scheduled_at,
                }
            )
            connection.execute(
                """
                UPDATE campaigns SET active_study_id = ?, active_action_id = ?,
                    version = ?, updated_at = ?
                WHERE workspace_id = ? AND campaign_id = ? AND version = ?
                """,
                (
                    updated.active_study_id,
                    action_id,
                    updated.version,
                    _iso(scheduled_at),
                    workspace_id,
                    campaign_id,
                    expected_version,
                ),
            )
            details = {
                "action_id": action_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "input_digest": str(action["input_digest"]),
                "candidate_digest": str(action["candidate_digest"]),
            }
            event = CampaignEvent(
                event_id=f"evt-{hashlib.sha256(f'retry:{action_id}:{idempotency_key}'.encode()).hexdigest()[:24]}",
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                sequence=self._next_event_sequence(connection, workspace_id, campaign_id),
                aggregate_version=updated.version,
                event_type="campaign:action-retry-scheduled",
                payload=details,
                actor_id=actor_id,
                credential_kind=credential_kind,
                correlation_id=correlation_id,
                idempotency_key=idempotency_key,
                created_at=scheduled_at,
            )
            self._insert_event(connection, event)
            self._insert_mutation(
                connection,
                workspace_id=workspace_id,
                actor_id=actor_id,
                mutation_kind=mutation_kind,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                campaign=updated,
                event=event,
                response_json=_json(
                    {"campaign": updated.model_dump(mode="json"), "details": details}
                ),
            )
        return OperationMutation(updated, event, details)

    def request_force_stop(
        self,
        workspace_id: str,
        campaign_id: str,
        action_id: str,
        expected_identity: RemoteRunIdentity,
        *,
        reason: str,
        expected_version: int,
        actor_id: str,
        credential_kind: CredentialKind,
        correlation_id: str,
        idempotency_key: str,
    ) -> OperationMutation:
        """Queue a worker force-stop only when the entire persisted identity matches."""

        self._require_initialized()
        identity_digest = canonical_hash(expected_identity.model_dump(mode="json"))
        mutation_kind = "campaign.action.force_stop"
        request_hash = canonical_hash(
            {
                "workspace_id": workspace_id,
                "campaign_id": campaign_id,
                "action_id": action_id,
                "identity_digest": identity_digest,
                "reason": reason,
                "expected_version": expected_version,
            }
        )
        with self._connection(immediate=True) as connection:
            replay = self._replay_operation(
                connection,
                workspace_id=workspace_id,
                actor_id=actor_id,
                mutation_kind=mutation_kind,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
            )
            if replay is not None:
                return replay
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (workspace_id, campaign_id),
            ).fetchone()
            if campaign_row is None:
                raise RecordNotFoundError("campaign not found")
            campaign = self._campaign_from_row(campaign_row)
            if campaign.version != expected_version:
                raise RevisionConflictError(expected_version, campaign.version)
            if campaign.active_action_id != action_id:
                raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
            remote = connection.execute(
                """
                SELECT r.identity_json, t.attempt_id
                FROM campaign_actions a
                JOIN campaign_attempts t ON t.workspace_id = a.workspace_id AND t.action_id = a.action_id
                JOIN campaign_remote_runs r ON r.workspace_id = t.workspace_id AND r.attempt_id = t.attempt_id
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.action_id = ?
                  AND t.status IN (?, ?)
                ORDER BY t.attempt_number DESC LIMIT 1
                """,
                (
                    workspace_id,
                    campaign_id,
                    action_id,
                    AttemptStatus.RUNNING.value,
                    AttemptStatus.UNKNOWN.value,
                ),
            ).fetchone()
            if remote is None:
                raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
            persisted = RemoteRunIdentity.model_validate_json(remote["identity_json"])
            if persisted != expected_identity:
                raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
            requested_at = utc_now()
            request_id = f"control-{hashlib.sha256(f'{action_id}:{idempotency_key}'.encode()).hexdigest()[:24]}"
            connection.execute(
                """
                INSERT INTO campaign_action_control_requests(
                    workspace_id, campaign_id, action_id, request_id, control,
                    expected_identity_digest, reason, state, actor_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'force_stop', ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    workspace_id,
                    campaign_id,
                    action_id,
                    request_id,
                    identity_digest,
                    reason,
                    actor_id,
                    _iso(requested_at),
                    _iso(requested_at),
                ),
            )
            updated = campaign.model_copy(
                update={"version": campaign.version + 1, "updated_at": requested_at}
            )
            connection.execute(
                """
                UPDATE campaigns SET version = ?, updated_at = ?
                WHERE workspace_id = ? AND campaign_id = ? AND version = ?
                """,
                (updated.version, _iso(requested_at), workspace_id, campaign_id, expected_version),
            )
            details = {
                "action_id": action_id,
                "attempt_id": str(remote["attempt_id"]),
                "request_id": request_id,
                "expected_identity_digest": identity_digest,
                "state": "pending",
            }
            event = CampaignEvent(
                event_id=f"evt-{hashlib.sha256(f'force-stop:{request_id}'.encode()).hexdigest()[:24]}",
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                sequence=self._next_event_sequence(connection, workspace_id, campaign_id),
                aggregate_version=updated.version,
                event_type="campaign:force-stop-requested",
                payload=details,
                actor_id=actor_id,
                credential_kind=credential_kind,
                correlation_id=correlation_id,
                idempotency_key=idempotency_key,
                created_at=requested_at,
            )
            self._insert_event(connection, event)
            self._insert_mutation(
                connection,
                workspace_id=workspace_id,
                actor_id=actor_id,
                mutation_kind=mutation_kind,
                idempotency_key=idempotency_key,
                request_hash=request_hash,
                campaign=updated,
                event=event,
                response_json=_json(
                    {"campaign": updated.model_dump(mode="json"), "details": details}
                ),
            )
        return OperationMutation(updated, event, details)

    def pending_force_stop_request(
        self, workspace_id: str, action_id: str, identity: RemoteRunIdentity
    ) -> str | None:
        identity_digest = canonical_hash(identity.model_dump(mode="json"))
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT request_id FROM campaign_action_control_requests
                WHERE workspace_id = ? AND action_id = ? AND control = 'force_stop'
                  AND expected_identity_digest = ? AND state = 'pending'
                ORDER BY created_at LIMIT 1
                """,
                (workspace_id, action_id, identity_digest),
            ).fetchone()
        return str(row["request_id"]) if row is not None else None

    def settle_force_stop_request(
        self, workspace_id: str, request_id: str, *, executed: bool
    ) -> None:
        settled_at = utc_now()
        with self._connection(immediate=True) as connection:
            connection.execute(
                """
                UPDATE campaign_action_control_requests SET state = ?, updated_at = ?
                WHERE workspace_id = ? AND request_id = ? AND state = 'pending'
                """,
                (
                    "executed" if executed else "identity_mismatch",
                    _iso(settled_at),
                    workspace_id,
                    request_id,
                ),
            )

    def append_remote_metrics(
        self,
        attempt: ActionAttempt,
        lines: tuple[str, ...],
        *,
        source: str,
        cursor_end: int,
        now: datetime | None = None,
    ) -> tuple[tuple[TrainingMetricPoint, ...], tuple[TrainingAlert, ...]]:
        """Idempotently persist complete metric lines before advancing their cursor."""

        if not lines:
            return (), ()
        observed_at = now or utc_now()
        points = parse_metric_lines(lines)
        alerts = detect_training_alerts(points)
        with self._connection(immediate=True) as connection:
            for point in points:
                for name, value in point.values.items():
                    existing = connection.execute(
                        """
                        SELECT metric_value FROM campaign_metric_points
                        WHERE workspace_id = ? AND attempt_id = ? AND source = ?
                          AND step = ? AND metric_name = ?
                        """,
                        (
                            attempt.workspace_id,
                            attempt.attempt_id,
                            source,
                            point.step,
                            name,
                        ),
                    ).fetchone()
                    if existing is not None and float(existing["metric_value"]) != value:
                        raise CampaignPersistenceError("campaign_metric_value_conflict")
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO campaign_metric_points(
                            workspace_id, attempt_id, source, step, metric_name,
                            metric_value, raw_sha256, observed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            attempt.workspace_id,
                            attempt.attempt_id,
                            source,
                            point.step,
                            name,
                            value,
                            point.raw_sha256,
                            _iso(observed_at),
                        ),
                    )
            for alert in alerts:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO campaign_training_alerts(
                        workspace_id, attempt_id, alert_code, step, metric_name,
                        severity, metric_value, message, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt.workspace_id,
                        attempt.attempt_id,
                        alert.code,
                        alert.step,
                        alert.metric_name,
                        alert.severity.value,
                        alert.metric_value,
                        alert.message,
                        _iso(observed_at),
                    ),
                )
            campaign_row = connection.execute(
                "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (attempt.workspace_id, attempt.campaign_id),
            ).fetchone()
            event_identity = f"metrics:{attempt.attempt_id}:{source}:{cursor_end}"
            event_id = f"evt-{hashlib.sha256(event_identity.encode()).hexdigest()[:24]}"
            if (
                connection.execute(
                    "SELECT 1 FROM campaign_events WHERE event_id = ?", (event_id,)
                ).fetchone()
                is None
            ):
                self._insert_event(
                    connection,
                    CampaignEvent(
                        event_id=event_id,
                        workspace_id=attempt.workspace_id,
                        campaign_id=attempt.campaign_id,
                        sequence=self._next_event_sequence(
                            connection, attempt.workspace_id, attempt.campaign_id
                        ),
                        aggregate_version=int(campaign_row["version"]),
                        event_type="campaign:training-metrics-appended",
                        payload={
                            "action_id": attempt.action_id,
                            "attempt_id": attempt.attempt_id,
                            "source": source,
                            "cursor_end": cursor_end,
                            "steps": sorted({point.step for point in points}),
                            "metric_names": sorted(
                                {name for point in points for name in point.values}
                            ),
                            "alert_count": len(alerts),
                        },
                        actor_id="campaign-controller",
                        credential_kind=CredentialKind.CONTROLLER,
                        correlation_id="worker-metric-stream",
                        idempotency_key=f"metrics-{attempt.attempt_id}-{cursor_end}",
                        created_at=observed_at,
                    ),
                )
        return points, alerts

    def get_metric_series(
        self,
        workspace_id: str,
        attempt_id: str,
        metric_name: str,
        *,
        source: str | None = None,
        after_step: int = -1,
        limit: int = 2000,
    ) -> tuple[MetricSeriesValue, ...]:
        self._require_initialized()
        if after_step < -1 or limit < 1 or limit > 5000:
            raise ValueError("campaign_metric_pagination_invalid")
        with self._connection() as connection:
            if source is None:
                rows = connection.execute(
                    """
                    SELECT source, step, metric_value, observed_at FROM campaign_metric_points
                    WHERE workspace_id = ? AND attempt_id = ? AND metric_name = ?
                      AND step > ?
                    ORDER BY source, step
                    LIMIT ?
                    """,
                    (workspace_id, attempt_id, metric_name, after_step, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT source, step, metric_value, observed_at FROM campaign_metric_points
                    WHERE workspace_id = ? AND attempt_id = ? AND metric_name = ? AND source = ?
                      AND step > ?
                    ORDER BY step
                    LIMIT ?
                    """,
                    (workspace_id, attempt_id, metric_name, source, after_step, limit),
                ).fetchall()
        return tuple(
            MetricSeriesValue(
                step=row["step"],
                source=row["source"],
                value=row["metric_value"],
                observed_at=row["observed_at"],
            )
            for row in rows
        )

    def list_artifacts(
        self, workspace_id: str, campaign_id: str
    ) -> tuple[CampaignArtifactRecord, ...]:
        self._require_initialized()
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM campaign_artifacts
                WHERE workspace_id = ? AND campaign_id = ?
                ORDER BY created_at, artifact_id
                """,
                (workspace_id, campaign_id),
            ).fetchall()
        return tuple(
            CampaignArtifactRecord(
                workspace_id=row["workspace_id"],
                campaign_id=row["campaign_id"],
                artifact_id=row["artifact_id"],
                producer_action_id=row["producer_action_id"],
                uri=row["uri"],
                sha256=row["sha256"],
                size_bytes=row["size_bytes"],
                schema_name=row["schema_name"],
                sealed=bool(row["sealed"]),
                valid=bool(row["valid"]),
                metadata=json.loads(row["metadata_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        )

    def get_artifact(
        self, workspace_id: str, campaign_id: str, artifact_id: str
    ) -> CampaignArtifactRecord:
        """Return one artifact scoped to its workspace and campaign."""

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM campaign_artifacts
                WHERE workspace_id = ? AND campaign_id = ? AND artifact_id = ?
                """,
                (workspace_id, campaign_id, artifact_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("campaign artifact not found")
        return CampaignArtifactRecord(
            workspace_id=row["workspace_id"],
            campaign_id=row["campaign_id"],
            artifact_id=row["artifact_id"],
            producer_action_id=row["producer_action_id"],
            uri=row["uri"],
            sha256=row["sha256"],
            size_bytes=row["size_bytes"],
            schema_name=row["schema_name"],
            sealed=bool(row["sealed"]),
            valid=bool(row["valid"]),
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def find_reusable_completion(
        self, workspace_id: str, result_key: str, *, stage: StageKind, exclude_action_id: str
    ) -> ReusableCompletion | None:
        """Completed action of one stage in the workspace whose content key matches.

        Attempts that executed their own stage are preferred over attempts that
        themselves reused a result, so the common case resolves without walking a
        reuse link at all; the newest row breaks the remaining tie.
        """

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.result_key = ? AND a.action_id != ?
                  AND a.stage_kind = ?
                  AND a.status = ? AND t.status = ? AND t.result_json IS NOT NULL
                ORDER BY json_extract(t.result_json, ?) IS NOT NULL,
                         t.updated_at DESC, t.attempt_id DESC LIMIT 1
                """,
                (
                    workspace_id,
                    result_key,
                    exclude_action_id,
                    stage.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                    _REUSE_SOURCE_JSON_PATH,
                ),
            ).fetchone()
            if row is None:
                return None
            attempt = self._attempt_from_row(row)
            artifact_rows = connection.execute(
                """
                SELECT uri, metadata_json FROM campaign_artifacts
                WHERE workspace_id = ? AND producer_action_id = ?
                  AND json_extract(metadata_json, '$.attempt_id') = ?
                """,
                (workspace_id, attempt.action_id, attempt.attempt_id),
            ).fetchall()
        manifest = self.get_attempt_result_manifest(workspace_id, attempt.attempt_id)
        metadata_by_path: dict[str, dict[str, Any]] = {}
        for output in manifest.outputs:
            reference = _artifact_reference(str(attempt.sealed_result_uri), output.path)
            for artifact in artifact_rows:
                if artifact["uri"] == reference:
                    metadata = json.loads(artifact["metadata_json"])
                    metadata.pop("attempt_id", None)
                    metadata_by_path[output.path] = metadata
                    break
            else:
                metadata_by_path[output.path] = {}
        return ReusableCompletion(
            attempt=attempt, manifest=manifest, artifact_metadata_by_path=metadata_by_path
        )

    def _completed_reuse_source(self, workspace_id: str, attempt_id: str) -> ActionAttempt | None:
        """Load one reuse source only when its action and its attempt are both completed."""

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE t.workspace_id = ? AND t.attempt_id = ?
                  AND a.status = ? AND t.status = ?
                """,
                (
                    workspace_id,
                    attempt_id,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchone()
        return None if row is None else self._attempt_from_row(row)

    def reuse_source_chain(
        self, attempt: ActionAttempt
    ) -> tuple[tuple[ActionAttempt, SealedActionResult], ...]:
        """Follow reuse links hop by hop, newest first, until an attempt that executed.

        Each hop carries the manifest this walk read, so a caller verifies exactly the
        manifests the resolution trusted.
        """

        try:
            manifest = self.get_attempt_result_manifest(attempt.workspace_id, attempt.attempt_id)
        except (RecordNotFoundError, CampaignPersistenceError):
            return ()
        chain: list[tuple[ActionAttempt, SealedActionResult]] = []
        seen = {attempt.attempt_id}
        current = attempt
        while True:
            source_id = reused_from_attempt_id(manifest)
            if source_id is None:
                return tuple(chain)
            if source_id in seen or len(chain) >= _REUSE_CHAIN_LIMIT:
                raise CampaignPersistenceError("campaign_reuse_source_invalid")
            source = self._completed_reuse_source(attempt.workspace_id, source_id)
            if source is None or source.stage != current.stage:
                raise CampaignPersistenceError("campaign_reuse_source_invalid")
            try:
                manifest = self.get_attempt_result_manifest(attempt.workspace_id, source_id)
            except (RecordNotFoundError, CampaignPersistenceError) as exc:
                raise CampaignPersistenceError("campaign_reuse_source_invalid") from exc
            seen.add(source_id)
            chain.append((source, manifest))
            current = source

    def reuse_source_attempt(self, attempt: ActionAttempt) -> ActionAttempt:
        """Resolve a reused attempt to the attempt whose execution produced its bytes."""

        chain = self.reuse_source_chain(attempt)
        return chain[-1][0] if chain else attempt

    def _completed_reusable_stage_links(
        self, workspace_id: str, campaign_id: str | None = None
    ) -> tuple[tuple[str, str, str | None], ...]:
        """Read (attempt, campaign, immediate reuse link) for completed reusable stages.

        Only the stages reuse can produce are scanned, from `REUSABLE_STAGES`, and
        each stored manifest is parsed once. A row whose link is null is an attempt
        that executed its own stage. A campaign narrows the scan for a reader that
        never follows a link out of its own campaign.
        """

        self._require_initialized()
        stage_placeholders = ", ".join("?" for _stage in _REUSABLE_STAGE_VALUES)
        campaign_clause = " AND a.campaign_id = ?" if campaign_id is not None else ""
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT t.attempt_id, a.campaign_id,
                       json_extract(t.result_json, ?) AS source_attempt_id
                FROM campaign_attempts t
                JOIN campaign_actions a
                  ON a.workspace_id = t.workspace_id AND a.action_id = t.action_id
                WHERE t.workspace_id = ? AND a.stage_kind IN ({stage_placeholders})
                  AND a.status = ? AND t.status = ?
                  AND t.result_json IS NOT NULL{campaign_clause}
                """,
                (
                    _REUSE_SOURCE_JSON_PATH,
                    workspace_id,
                    *_REUSABLE_STAGE_VALUES,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                    *((campaign_id,) if campaign_id is not None else ()),
                ),
            ).fetchall()
        return tuple(
            (
                str(row["attempt_id"]),
                str(row["campaign_id"]),
                (
                    str(row["source_attempt_id"])
                    if isinstance(row["source_attempt_id"], str) and row["source_attempt_id"]
                    else None
                ),
            )
            for row in rows
        )

    def reuse_source_links(self, workspace_id: str, campaign_id: str) -> dict[str, str]:
        """Immediate stored reuse link of each completed reusable stage in one campaign.

        This is the consuming attempt's own sealed statement. No chain is walked and
        no source is verified, so a projection of it cannot fail on a damaged link,
        and the scan is narrowed to the campaign because no link is followed.
        """

        return {
            attempt_id: source
            for attempt_id, _campaign, source in self._completed_reusable_stage_links(
                workspace_id, campaign_id
            )
            if source is not None
        }

    def resolved_reuse_links(self, workspace_id: str, campaign_id: str) -> dict[str, str]:
        """Map each reused stage of one campaign to the attempt that executed it.

        Preconditions: only reusable-stage attempts whose action and attempt are both
        completed are considered, and a chain is kept only when it ends at such an
        attempt that carries no reuse link of its own. A cyclic, over-long, or
        unresolvable chain is dropped from the map rather than raised, so one damaged
        link costs its own study its dataset record instead of failing the projection.
        The query is workspace-scoped because a chain can leave the consuming
        campaign; `reuse_source_chain` is the verifying walk that execution binds to.
        """

        rows = self._completed_reusable_stage_links(workspace_id)
        sources = {attempt_id: source for attempt_id, _campaign, source in rows if source}
        executed = {attempt_id for attempt_id, _campaign, source in rows if source is None}
        resolved: dict[str, str] = {}
        for attempt_id, campaign, source in rows:
            if campaign != campaign_id or source is None:
                continue
            seen = {attempt_id}
            current = source
            while True:
                if current in executed:
                    resolved[attempt_id] = current
                    break
                if current not in sources or current in seen or len(seen) > _REUSE_CHAIN_LIMIT:
                    break
                seen.add(current)
                current = sources[current]
        return resolved

    def completed_stage_outputs(
        self, workspace_id: str, campaign_id: str, study_id: str, stage: StageKind
    ) -> tuple[ArtifactOutput, ...] | None:
        """Sealed outputs of the study's completed attempt for one stage, if any."""

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.study_id = ?
                  AND a.stage_kind = ? AND a.status = ? AND t.status = ?
                  AND t.result_json IS NOT NULL
                ORDER BY t.attempt_number DESC LIMIT 1
                """,
                (
                    workspace_id,
                    campaign_id,
                    study_id,
                    stage.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchone()
        if row is None:
            return None
        return self.get_attempt_result_manifest(workspace_id, row["attempt_id"]).outputs

    def get_dataset_version_spec(self, workspace_id: str, project_id: str, dataset_version_id: str):
        """Load one registered dataset as its typed immutable ledger contract."""

        from bashgym.ledger.contracts import DatasetVersionSpec

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM ledger_dataset_versions
                WHERE workspace_id = ? AND project_id = ? AND dataset_version_id = ?
                """,
                (workspace_id, project_id, dataset_version_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("registered dataset version not found")
        return DatasetVersionSpec(
            workspace_id=row["workspace_id"],
            project_id=row["project_id"],
            dataset_id=row["dataset_id"],
            dataset_version_id=row["dataset_version_id"],
            source_uri=row["source_uri"],
            content_digest=row["content_digest"],
            split_manifest=json.loads(row["split_manifest_json"]),
            row_counts=json.loads(row["row_counts_json"]),
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def get_evaluation_suite_spec(
        self, workspace_id: str, project_id: str, evaluation_suite_id: str
    ):
        """Load one registered evaluator as its typed immutable ledger contract."""

        from bashgym.ledger.contracts import EvaluationSuiteSpec

        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM ledger_evaluation_suites
                WHERE workspace_id = ? AND project_id = ? AND evaluation_suite_id = ?
                """,
                (workspace_id, project_id, evaluation_suite_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("registered evaluation suite not found")
        return EvaluationSuiteSpec(
            workspace_id=row["workspace_id"],
            project_id=row["project_id"],
            evaluation_suite_id=row["evaluation_suite_id"],
            name=row["name"],
            task_type=row["task_type"],
            dataset_version_id=row["dataset_version_id"],
            metric_contract=json.loads(row["metric_contract_json"]),
            code_digest=row["code_digest"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def sealed_full_training_inputs(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        evaluation_stage_index: int,
    ) -> tuple[SealedStageArtifactInput, ...]:
        """Derive exact model uploads from the immediately preceding full-training seal."""

        _source, inputs = self.sealed_full_training_launch_inputs(
            workspace_id,
            campaign_id,
            study_id,
            evaluation_stage_index,
        )
        return inputs

    def completed_data_build_attempt(
        self, workspace_id: str, campaign_id: str, study_id: str, stage_index: int
    ) -> ActionAttempt:
        """Return the study's own completed remote data build at one plan stage index."""

        if stage_index < 0:
            raise CampaignPersistenceError("campaign_training_dataset_missing")
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.study_id = ?
                  AND a.stage_index = ? AND a.stage_kind = ?
                  AND a.status = ? AND t.status = ?
                ORDER BY t.attempt_number DESC LIMIT 1
                """,
                (
                    workspace_id,
                    campaign_id,
                    study_id,
                    stage_index,
                    StageKind.DATA_BUILD.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchone()
        if row is None or not str(row["sealed_result_uri"] or "").startswith(
            "bashgym-remote-seal://"
        ):
            raise CampaignPersistenceError("campaign_training_dataset_missing")
        return self._attempt_from_row(row)

    def remote_resident_data_build_source(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        training_stage_index: int,
    ) -> RemoteResidentDatasetSource:
        """Resolve the immediately preceding remote DATA_BUILD without copying rows.

        The consuming study's own completed data build binds the plan edge; when that
        attempt reused a content-identical result, every physical fact is read from the
        producing attempt named by its sealed manifest.
        """

        from bashgym.campaigns.autoresearch_dataset import (
            AUTORESEARCH_DATASET_FILE_SCHEMA,
            AUTORESEARCH_DATASET_RECEIPT_FILENAME,
            AUTORESEARCH_DATASET_RECEIPT_SCHEMA,
            AutoResearchDatasetReceipt,
        )

        if training_stage_index < 1:
            raise CampaignPersistenceError("campaign_training_dataset_missing")
        attempt = self.completed_data_build_attempt(
            workspace_id, campaign_id, study_id, training_stage_index - 1
        )
        source = self.reuse_source_attempt(attempt)
        if not str(source.sealed_result_uri or "").startswith("bashgym-remote-seal://"):
            raise CampaignPersistenceError("campaign_training_dataset_invalid")
        self._require_initialized()
        with self._connection() as connection:
            artifact_rows = connection.execute(
                """
                SELECT * FROM campaign_artifacts
                WHERE workspace_id = ? AND campaign_id = ? AND producer_action_id = ?
                  AND schema_name IN (?, ?) AND sealed = 1 AND valid = 1
                  AND json_extract(metadata_json, '$.attempt_id') = ?
                ORDER BY schema_name, uri
                """,
                (
                    workspace_id,
                    source.campaign_id,
                    source.action_id,
                    AUTORESEARCH_DATASET_FILE_SCHEMA,
                    AUTORESEARCH_DATASET_RECEIPT_SCHEMA,
                    source.attempt_id,
                ),
            ).fetchall()
        receipt_rows = [
            artifact
            for artifact in artifact_rows
            if artifact["schema_name"] == AUTORESEARCH_DATASET_RECEIPT_SCHEMA
        ]
        data_rows = [
            artifact
            for artifact in artifact_rows
            if artifact["schema_name"] == AUTORESEARCH_DATASET_FILE_SCHEMA
        ]
        if len(receipt_rows) != 1 or not data_rows:
            raise CampaignPersistenceError("campaign_training_dataset_missing")
        receipt_row = receipt_rows[0]
        receipt_metadata = json.loads(receipt_row["metadata_json"])
        try:
            receipt = AutoResearchDatasetReceipt.model_validate(
                receipt_metadata["normalized_dataset_receipt"]
            )
            project_id = receipt_metadata["ledger_project_id"]
            dataset_id = receipt_metadata["dataset_id"]
            dataset_version_id = receipt_metadata["dataset_version_id"]
        except (KeyError, TypeError, ValueError) as exc:
            raise CampaignPersistenceError("campaign_training_dataset_invalid") from exc
        if (
            receipt_row["uri"]
            != _artifact_reference(
                str(source.sealed_result_uri), AUTORESEARCH_DATASET_RECEIPT_FILENAME
            )
            or receipt_metadata.get("attempt_id") != source.attempt_id
            or receipt_metadata.get("content_digest") != receipt.content_digest
        ):
            raise CampaignPersistenceError("campaign_training_dataset_invalid")
        try:
            version = self.get_dataset_version_spec(
                workspace_id,
                project_id,
                dataset_version_id,
            )
        except RecordNotFoundError as exc:
            raise CampaignPersistenceError("campaign_training_dataset_invalid") from exc
        if (
            version.dataset_id != dataset_id
            or version.content_digest != receipt.content_digest
            or version.source_uri
            != f"autoresearch-remote-dataset://sha256/{receipt.content_digest}"
            or version.metadata.get("producer_action_id") != source.action_id
            or version.metadata.get("producer_attempt_id") != source.attempt_id
        ):
            raise CampaignPersistenceError("campaign_training_dataset_invalid")
        expected_receipt_files = {
            (item.path, item.sha256, item.size_bytes) for item in receipt.files
        }
        actual_artifact_files: set[tuple[str, str, int]] = set()
        resident_files: list[RemoteResidentDatasetFile] = []
        for artifact in data_rows:
            metadata = json.loads(artifact["metadata_json"])
            relative_path = metadata.get("relative_path")
            output_path = f"dataset/{relative_path}" if isinstance(relative_path, str) else ""
            if (
                not relative_path
                or artifact["uri"]
                != _artifact_reference(str(source.sealed_result_uri), output_path)
                or metadata.get("attempt_id") != source.attempt_id
                or metadata.get("dataset_version_id") != dataset_version_id
                or metadata.get("content_digest") != receipt.content_digest
            ):
                raise CampaignPersistenceError("campaign_training_dataset_invalid")
            actual_artifact_files.add((output_path, artifact["sha256"], artifact["size_bytes"]))
            resident_files.append(
                RemoteResidentDatasetFile(
                    remote_relative_path=relative_path,
                    sha256=artifact["sha256"],
                    size_bytes=artifact["size_bytes"],
                )
            )
        if actual_artifact_files != expected_receipt_files:
            raise CampaignPersistenceError("campaign_training_dataset_invalid")
        remote_run = self.get_remote_run(workspace_id, source.attempt_id)
        if remote_run is None or remote_run.identity.run_id != source.attempt_id:
            raise CampaignPersistenceError("campaign_training_dataset_invalid")
        return RemoteResidentDatasetSource(
            campaign_id=source.campaign_id,
            study_id=source.study_id,
            action_id=source.action_id,
            attempt_id=source.attempt_id,
            stage_index=training_stage_index - 1,
            compute_profile_id=remote_run.identity.compute_profile_id,
            remote_dataset_path=f"{remote_run.identity.remote_run_directory}/dataset",
            dataset_id=dataset_id,
            dataset_version_id=dataset_version_id,
            content_digest=receipt.content_digest,
            files=tuple(sorted(resident_files, key=lambda item: item.remote_relative_path)),
        )

    def remote_resident_training_parent_source(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
    ) -> RemoteResidentModelSource | None:
        """Resolve the exact completed parent checkpoint for a candidate branch."""

        self._require_initialized()
        with self._connection() as connection:
            study = connection.execute(
                """
                SELECT proposal_id FROM campaign_studies
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (workspace_id, campaign_id, study_id),
            ).fetchone()
            if study is None:
                raise RecordNotFoundError("campaign study not found")
            controls_exist = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'autoresearch_proposal_controls'"
            ).fetchone()
            if controls_exist is None:
                return None
            control = connection.execute(
                """
                SELECT role, parent_proposal_id FROM autoresearch_proposal_controls
                WHERE workspace_id = ? AND campaign_id = ? AND proposal_id = ?
                """,
                (workspace_id, campaign_id, study["proposal_id"]),
            ).fetchone()
            if control is None or control["role"] == "baseline":
                return None
            parent_proposal_id = control["parent_proposal_id"]
            if control["role"] != "candidate" or not parent_proposal_id:
                raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
            parent_control = connection.execute(
                """
                SELECT role FROM autoresearch_proposal_controls
                WHERE workspace_id = ? AND campaign_id = ? AND proposal_id = ?
                """,
                (workspace_id, campaign_id, parent_proposal_id),
            ).fetchone()
            if parent_control is None:
                raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
            if parent_control["role"] == "baseline":
                return None
            if parent_control["role"] != "candidate":
                raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
            outcome = connection.execute(
                """
                SELECT result_json, decision_json FROM autoresearch_results
                WHERE workspace_id = ? AND campaign_id = ? AND proposal_id = ?
                """,
                (workspace_id, campaign_id, parent_proposal_id),
            ).fetchone()
            if outcome is None:
                raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
            try:
                result = json.loads(outcome["result_json"])
                decision = json.loads(outcome["decision_json"])
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise CampaignPersistenceError(
                    "campaign_training_parent_checkpoint_invalid"
                ) from exc
            parent_study_id = result.get("study_id")
            attempt_ids = result.get("attempt_ids")
            if (
                result.get("workspace_id") != workspace_id
                or result.get("campaign_id") != campaign_id
                or result.get("proposal_id") != parent_proposal_id
                or result.get("provenance") != "real"
                or result.get("outcome") != "completed"
                or not isinstance(parent_study_id, str)
                or not isinstance(attempt_ids, list)
                or not attempt_ids
                or any(not isinstance(attempt_id, str) for attempt_id in attempt_ids)
                or decision.get("proposal_id") != parent_proposal_id
                or decision.get("decision") not in {"keep", "discard"}
            ):
                raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
            parent_study = connection.execute(
                """
                SELECT proposal_id FROM campaign_studies
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (workspace_id, campaign_id, parent_study_id),
            ).fetchone()
            stage_rows = connection.execute(
                """
                SELECT DISTINCT a.stage_index FROM campaign_actions a
                JOIN campaign_attempts t
                  ON t.workspace_id = a.workspace_id AND t.action_id = a.action_id
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.study_id = ?
                  AND a.stage_kind = ? AND a.status = ? AND t.status = ?
                ORDER BY a.stage_index
                """,
                (
                    workspace_id,
                    campaign_id,
                    parent_study_id,
                    StageKind.FULL_TRAINING.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchall()
        if (
            parent_study is None
            or parent_study["proposal_id"] != parent_proposal_id
            or len(stage_rows) != 1
        ):
            raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
        source = self.remote_resident_full_training_source(
            workspace_id,
            campaign_id,
            parent_study_id,
            int(stage_rows[0]["stage_index"]) + 1,
        )
        if source.attempt_id not in attempt_ids:
            raise CampaignPersistenceError("campaign_training_parent_checkpoint_invalid")
        return source

    def remote_resident_full_training_source(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        evaluation_stage_index: int,
    ) -> RemoteResidentModelSource:
        """Resolve the preceding SSH checkpoint without materializing it locally."""

        if evaluation_stage_index < 1:
            raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_missing")
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.study_id = ?
                  AND a.stage_index = ? AND a.stage_kind = ?
                  AND a.status = ? AND t.status = ?
                ORDER BY t.attempt_number DESC LIMIT 1
                """,
                (
                    workspace_id,
                    campaign_id,
                    study_id,
                    evaluation_stage_index - 1,
                    StageKind.FULL_TRAINING.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchone()
            if row is None or not str(row["sealed_result_uri"] or "").startswith(
                "bashgym-remote-seal://"
            ):
                raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_missing")
            attempt = self._attempt_from_row(row)
            artifact_rows = connection.execute(
                """
                SELECT * FROM campaign_artifacts
                WHERE workspace_id = ? AND campaign_id = ? AND producer_action_id = ?
                  AND schema_name = ? AND sealed = 1 AND valid = 1
                  AND json_extract(metadata_json, '$.attempt_id') = ?
                ORDER BY json_extract(metadata_json, '$.relative_path')
                """,
                (
                    workspace_id,
                    campaign_id,
                    attempt.action_id,
                    "huggingface_model_file.v1",
                    attempt.attempt_id,
                ),
            ).fetchall()
        remote_run = self.get_remote_run(workspace_id, attempt.attempt_id)
        if remote_run is None or remote_run.identity.run_id != attempt.attempt_id:
            raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_invalid")
        files: list[RemoteResidentModelFile] = []
        for artifact_row in artifact_rows:
            metadata = json.loads(artifact_row["metadata_json"])
            relative_path = metadata.get("relative_path")
            expected_uri = _artifact_reference(
                str(row["sealed_result_uri"]), f"final/{relative_path}"
            )
            if (
                not isinstance(relative_path, str)
                or not relative_path
                or artifact_row["uri"] != expected_uri
                or metadata.get("attempt_id") != attempt.attempt_id
            ):
                raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_invalid")
            files.append(
                RemoteResidentModelFile(
                    remote_relative_path=f"model/{relative_path}",
                    sha256=artifact_row["sha256"],
                    size_bytes=artifact_row["size_bytes"],
                )
            )
        if not files:
            raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_missing")
        return RemoteResidentModelSource(
            campaign_id=campaign_id,
            study_id=study_id,
            action_id=attempt.action_id,
            attempt_id=attempt.attempt_id,
            stage_index=evaluation_stage_index - 1,
            compute_profile_id=remote_run.identity.compute_profile_id,
            remote_model_path=f"{remote_run.identity.remote_run_directory}/final",
            files=tuple(files),
        )

    def sealed_full_training_launch_inputs(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        evaluation_stage_index: int,
    ) -> tuple[SealedStageArtifactSource, tuple[SealedStageArtifactInput, ...]]:
        """Return the exact preceding training identity and all sealed model inputs."""

        if evaluation_stage_index < 1:
            raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_missing")
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.study_id = ?
                  AND a.stage_index = ? AND a.stage_kind = ?
                  AND a.status = ? AND t.status = ?
                ORDER BY t.attempt_number DESC LIMIT 1
                """,
                (
                    workspace_id,
                    campaign_id,
                    study_id,
                    evaluation_stage_index - 1,
                    StageKind.FULL_TRAINING.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchone()
            if row is None or row["sealed_result_uri"] is None:
                raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_missing")
            attempt = self._attempt_from_row(row)
            artifact_rows = connection.execute(
                """
                SELECT * FROM campaign_artifacts
                WHERE workspace_id = ? AND campaign_id = ? AND producer_action_id = ?
                  AND schema_name = ? AND sealed = 1 AND valid = 1
                  AND json_extract(metadata_json, '$.attempt_id') = ?
                ORDER BY uri
                """,
                (
                    workspace_id,
                    campaign_id,
                    attempt.action_id,
                    "huggingface_model_file.v1",
                    attempt.attempt_id,
                ),
            ).fetchall()
        seal_root = Path(attempt.sealed_result_uri).resolve()
        inputs: list[SealedStageArtifactInput] = []
        for artifact_row in artifact_rows:
            local_path = Path(artifact_row["uri"])
            try:
                relative = local_path.resolve(strict=True).relative_to(seal_root).as_posix()
            except (OSError, ValueError) as exc:
                raise CampaignPersistenceError(
                    "campaign_evaluation_training_checkpoint_invalid"
                ) from exc
            if not relative.startswith("final/"):
                raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_invalid")
            inputs.append(
                SealedStageArtifactInput(
                    campaign_artifact_id=artifact_row["artifact_id"],
                    sha256=artifact_row["sha256"],
                    size_bytes=artifact_row["size_bytes"],
                    schema_name=artifact_row["schema_name"],
                    local_sealed_path=local_path,
                    remote_relative_path=f"model/{relative.removeprefix('final/')}",
                )
            )
        if not inputs:
            raise CampaignPersistenceError("campaign_evaluation_training_checkpoint_missing")
        return (
            SealedStageArtifactSource(
                campaign_id=campaign_id,
                study_id=study_id,
                action_id=attempt.action_id,
                attempt_id=attempt.attempt_id,
                stage_index=evaluation_stage_index - 1,
            ),
            tuple(inputs),
        )

    def get_immediately_preceding_training_attempt(
        self,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        evaluation_action_id: str,
    ) -> tuple[ActionAttempt, int]:
        """Rederive the one completed full-training attempt immediately before evaluation."""

        self._require_initialized()
        with self._connection() as connection:
            evaluation = connection.execute(
                """
                SELECT stage_index, stage_kind FROM campaign_actions
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ? AND action_id = ?
                """,
                (workspace_id, campaign_id, study_id, evaluation_action_id),
            ).fetchone()
            if (
                evaluation is None
                or evaluation["stage_kind"] != StageKind.DEVELOPMENT_EVALUATION.value
                or int(evaluation["stage_index"]) < 1
            ):
                raise RecordNotFoundError("development evaluation action not found")
            source_index = int(evaluation["stage_index"]) - 1
            row = connection.execute(
                self._attempt_select()
                + """
                WHERE a.workspace_id = ? AND a.campaign_id = ? AND a.study_id = ?
                  AND a.stage_index = ? AND a.stage_kind = ?
                  AND a.status = ? AND t.status = ?
                ORDER BY t.attempt_number DESC LIMIT 1
                """,
                (
                    workspace_id,
                    campaign_id,
                    study_id,
                    source_index,
                    StageKind.FULL_TRAINING.value,
                    ActionStatus.COMPLETED.value,
                    AttemptStatus.COMPLETED.value,
                ),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("immediately preceding full-training attempt not found")
        return self._attempt_from_row(row), source_index

    @staticmethod
    def _evaluation_model_manifest_digest(
        inputs: tuple[SealedStageArtifactInput, ...],
    ) -> str:
        return canonical_model_manifest_digest(inputs)

    def list_artifact_page(
        self,
        workspace_id: str,
        campaign_id: str,
        *,
        after_cursor: str | None = None,
        limit: int = 50,
    ) -> tuple[tuple[CampaignArtifactRecord, ...], str | None, bool]:
        """Return an append-stable artifact page with an opaque continuation cursor."""

        self._require_initialized()
        limit = max(1, min(limit, 200))
        after_sequence = _decode_artifact_cursor(after_cursor) if after_cursor else 0
        with self._connection() as connection:
            campaign = connection.execute(
                "SELECT 1 FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (workspace_id, campaign_id),
            ).fetchone()
            if campaign is None:
                raise RecordNotFoundError("campaign not found")
            rows = connection.execute(
                """
                SELECT rowid AS artifact_sequence, * FROM campaign_artifacts
                WHERE workspace_id = ? AND campaign_id = ? AND rowid > ?
                ORDER BY rowid LIMIT ?
                """,
                (workspace_id, campaign_id, after_sequence, limit + 1),
            ).fetchall()
        has_more = len(rows) > limit
        page_rows = rows[:limit]
        artifacts = tuple(
            CampaignArtifactRecord(
                workspace_id=row["workspace_id"],
                campaign_id=row["campaign_id"],
                artifact_id=row["artifact_id"],
                producer_action_id=row["producer_action_id"],
                uri=row["uri"],
                sha256=row["sha256"],
                size_bytes=row["size_bytes"],
                schema_name=row["schema_name"],
                sealed=bool(row["sealed"]),
                valid=bool(row["valid"]),
                metadata=json.loads(row["metadata_json"]),
                created_at=row["created_at"],
            )
            for row in page_rows
        )
        next_cursor = (
            _encode_artifact_cursor(int(page_rows[-1]["artifact_sequence"]))
            if has_more and page_rows
            else None
        )
        return artifacts, next_cursor, has_more

    def store_retrieval_evaluation(
        self,
        workspace_id: str,
        campaign_id: str,
        artifact: RetrievalEvaluationArtifact,
        *,
        now: datetime | None = None,
    ) -> str:
        """Store immutable evaluation evidence with content-addressed identity."""

        created_at = now or utc_now()
        evaluation_id = f"eval-{canonical_hash(artifact.model_dump(mode='json'))[:24]}"
        payload = _json(artifact.model_dump(mode="json"))
        with self._connection(immediate=True) as connection:
            existing = connection.execute(
                """
                SELECT evaluation_json FROM campaign_evaluations
                WHERE workspace_id = ? AND evaluation_id = ?
                """,
                (workspace_id, evaluation_id),
            ).fetchone()
            if existing is not None:
                if existing["evaluation_json"] != payload:
                    raise CampaignPersistenceError("campaign_evaluation_identity_conflict")
                return evaluation_id
            connection.execute(
                """
                INSERT INTO campaign_evaluations(
                    workspace_id, campaign_id, evaluation_id, evaluation_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (workspace_id, campaign_id, evaluation_id, payload, _iso(created_at)),
            )
        return evaluation_id

    def get_retrieval_evaluation(
        self, workspace_id: str, evaluation_id: str
    ) -> RetrievalEvaluationArtifact:
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT evaluation_json FROM campaign_evaluations
                WHERE workspace_id = ? AND evaluation_id = ?
                """,
                (workspace_id, evaluation_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("campaign evaluation not found")
        return RetrievalEvaluationArtifact.model_validate_json(row["evaluation_json"])

    def store_development_comparison(
        self,
        workspace_id: str,
        campaign_id: str,
        comparison: DevelopmentComparison,
        *,
        now: datetime | None = None,
    ) -> str:
        """Persist a deterministic gate result without granting promotion authority."""

        created_at = now or utc_now()
        decision_id = f"gate-{comparison.comparison_digest[:24]}"
        payload = _json(comparison.model_dump(mode="json"))
        with self._connection(immediate=True) as connection:
            existing = connection.execute(
                """
                SELECT decision_json FROM campaign_gate_decisions
                WHERE workspace_id = ? AND decision_id = ?
                """,
                (workspace_id, decision_id),
            ).fetchone()
            if existing is not None:
                if existing["decision_json"] != payload:
                    raise CampaignPersistenceError("campaign_gate_identity_conflict")
                return decision_id
            blocking_human_work = connection.execute(
                """
                SELECT 1
                FROM campaign_human_work AS work
                JOIN campaigns AS campaign
                  ON campaign.workspace_id = work.workspace_id
                 AND campaign.campaign_id = work.campaign_id
                WHERE work.workspace_id = ? AND work.campaign_id = ?
                  AND work.campaign_revision = campaign.manifest_revision
                  AND work.blocking = 1
                  AND work.state NOT IN ('submitted', 'replaced')
                LIMIT 1
                """,
                (workspace_id, campaign_id),
            ).fetchone()
            if blocking_human_work is not None:
                raise CampaignPersistenceError("campaign_human_work_incomplete")
            connection.execute(
                """
                INSERT INTO campaign_gate_decisions(
                    workspace_id, campaign_id, decision_id, decision_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (workspace_id, campaign_id, decision_id, payload, _iso(created_at)),
            )
        return decision_id

    def get_development_comparison(
        self, workspace_id: str, decision_id: str
    ) -> DevelopmentComparison:
        self._require_initialized()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT decision_json FROM campaign_gate_decisions
                WHERE workspace_id = ? AND decision_id = ?
                """,
                (workspace_id, decision_id),
            ).fetchone()
        if row is None:
            raise RecordNotFoundError("campaign gate decision not found")
        return DevelopmentComparison.model_validate_json(row["decision_json"])

    def list_development_comparisons(
        self, workspace_id: str, campaign_id: str
    ) -> tuple[DevelopmentComparison, ...]:
        self._require_initialized()
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT decision_json FROM campaign_gate_decisions
                WHERE workspace_id = ? AND campaign_id = ?
                ORDER BY created_at, decision_id
                """,
                (workspace_id, campaign_id),
            ).fetchall()
        return tuple(
            DevelopmentComparison.model_validate_json(row["decision_json"]) for row in rows
        )

    def register_remote_identity(
        self,
        attempt: ActionAttempt,
        identity: RemoteRunIdentity,
        *,
        now: datetime | None = None,
    ) -> RemoteRunRecord:
        """Persist launch identity transactionally before another remote operation."""

        registered_at = now or utc_now()
        if attempt.claim_generation < 1 or attempt.status != AttemptStatus.RUNNING:
            raise ActionClaimConflictError(ActionClaimConflictError.code)
        with self._connection(immediate=True) as connection:
            attempt_row = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone()
            if attempt_row is None:
                raise RecordNotFoundError("campaign attempt not found")
            current = self._attempt_from_row(attempt_row)
            if (
                current.status != AttemptStatus.RUNNING
                or current.claim_generation != attempt.claim_generation
            ):
                raise ActionClaimConflictError(ActionClaimConflictError.code)
            existing = connection.execute(
                "SELECT * FROM campaign_remote_runs WHERE workspace_id = ? AND attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone()
            if existing is not None:
                record = self._remote_run_from_row(existing)
                if (
                    record.claim_generation != attempt.claim_generation
                    or record.identity != identity
                ):
                    raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
                return record
            connection.execute(
                """
                INSERT INTO campaign_remote_runs(
                    workspace_id, attempt_id, claim_generation, identity_json, state,
                    metric_cursor_json, log_cursor_json, last_observation_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    attempt.workspace_id,
                    attempt.attempt_id,
                    attempt.claim_generation,
                    _json(identity.model_dump(mode="json")),
                    RemoteRunState.RUNNING.value,
                    _json(RemoteStreamCursor().model_dump(mode="json")),
                    _json(RemoteStreamCursor().model_dump(mode="json")),
                    _iso(registered_at),
                    _iso(registered_at),
                ),
            )
            campaign_row = connection.execute(
                "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (attempt.workspace_id, attempt.campaign_id),
            ).fetchone()
            event_identity = f"remote:{attempt.attempt_id}:{attempt.claim_generation}"
            self._insert_event(
                connection,
                CampaignEvent(
                    event_id=f"evt-{hashlib.sha256(event_identity.encode()).hexdigest()[:24]}",
                    workspace_id=attempt.workspace_id,
                    campaign_id=attempt.campaign_id,
                    sequence=self._next_event_sequence(
                        connection, attempt.workspace_id, attempt.campaign_id
                    ),
                    aggregate_version=int(campaign_row["version"]),
                    event_type="campaign:remote-run-registered",
                    payload={
                        "action_id": attempt.action_id,
                        "attempt_id": attempt.attempt_id,
                        "compute_profile_id": identity.compute_profile_id,
                        "run_id": identity.run_id,
                        "claim_generation": attempt.claim_generation,
                    },
                    actor_id="campaign-controller",
                    credential_kind=CredentialKind.CONTROLLER,
                    correlation_id="worker-remote-launch",
                    idempotency_key=f"remote-{attempt.attempt_id}-{attempt.claim_generation}",
                    created_at=registered_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM campaign_remote_runs WHERE workspace_id = ? AND attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone()
        return self._remote_run_from_row(row)

    def adopt_remote_attempt(
        self,
        attempt: ActionAttempt,
        leader: LeaseRecord,
        *,
        ttl: timedelta,
        now: datetime | None = None,
    ) -> ActionAttempt:
        """Fence and adopt an expired remote process without relaunching it."""

        adopted_at = now or utc_now()
        expires_at = adopted_at + ttl
        with self._connection(immediate=True) as connection:
            self._require_leader(connection, leader, adopted_at)
            lease_key = f"action:{attempt.action_id}"
            lease = connection.execute(
                "SELECT * FROM campaign_scheduler_leases WHERE lease_key = ?",
                (lease_key,),
            ).fetchone()
            if lease is None or _dt(lease["expires_at"]) > adopted_at:
                raise LeaseBusyError(LeaseBusyError.code)
            generation = int(lease["generation"]) + 1
            connection.execute(
                """
                UPDATE campaign_scheduler_leases SET owner_id = ?, generation = ?,
                    expires_at = ?, heartbeat_at = ? WHERE lease_key = ?
                """,
                (
                    leader.owner_id,
                    generation,
                    _iso(expires_at),
                    _iso(adopted_at),
                    lease_key,
                ),
            )
            cursor = connection.execute(
                """
                UPDATE campaign_attempts SET status = ?, claim_generation = ?,
                    lease_owner = ?, lease_expires_at = ?, heartbeat_at = ?, updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND claim_generation = ?
                  AND status IN (?, ?)
                """,
                (
                    AttemptStatus.RUNNING.value,
                    generation,
                    leader.owner_id,
                    _iso(expires_at),
                    _iso(adopted_at),
                    _iso(adopted_at),
                    attempt.workspace_id,
                    attempt.attempt_id,
                    attempt.claim_generation,
                    AttemptStatus.RUNNING.value,
                    AttemptStatus.UNKNOWN.value,
                ),
            )
            if cursor.rowcount != 1:
                raise ActionClaimConflictError(ActionClaimConflictError.code)
            connection.execute(
                """
                UPDATE campaign_actions SET status = ?, version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND action_id = ? AND status IN (?, ?)
                """,
                (
                    ActionStatus.RUNNING.value,
                    _iso(adopted_at),
                    attempt.workspace_id,
                    attempt.action_id,
                    ActionStatus.RUNNING.value,
                    ActionStatus.UNKNOWN.value,
                ),
            )
            connection.execute(
                """
                UPDATE campaign_remote_runs SET claim_generation = ?, updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND claim_generation = ?
                """,
                (
                    generation,
                    _iso(adopted_at),
                    attempt.workspace_id,
                    attempt.attempt_id,
                    attempt.claim_generation,
                ),
            )
            campaign_row = connection.execute(
                "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (attempt.workspace_id, attempt.campaign_id),
            ).fetchone()
            event_identity = f"adopt:{attempt.attempt_id}:{generation}"
            self._insert_event(
                connection,
                CampaignEvent(
                    event_id=f"evt-{hashlib.sha256(event_identity.encode()).hexdigest()[:24]}",
                    workspace_id=attempt.workspace_id,
                    campaign_id=attempt.campaign_id,
                    sequence=self._next_event_sequence(
                        connection, attempt.workspace_id, attempt.campaign_id
                    ),
                    aggregate_version=int(campaign_row["version"]),
                    event_type="campaign:remote-run-adopted",
                    payload={
                        "action_id": attempt.action_id,
                        "attempt_id": attempt.attempt_id,
                        "claim_generation": generation,
                    },
                    actor_id="campaign-controller",
                    credential_kind=CredentialKind.CONTROLLER,
                    correlation_id=f"worker-{leader.owner_id}",
                    idempotency_key=f"adopt-{attempt.attempt_id}-{generation}",
                    created_at=adopted_at,
                ),
            )
            updated = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone()
        return self._attempt_from_row(updated)

    def defer_unlaunched_remote_attempt(
        self,
        attempt: ActionAttempt,
        *,
        worker_id: str,
        reasons: tuple[str, ...],
        now: datetime | None = None,
    ) -> ActionAttempt:
        """Return a capacity-blocked, never-launched claim to the durable queue."""

        deferred_at = now or utc_now()
        with self._connection(immediate=True) as connection:
            if connection.execute(
                "SELECT 1 FROM campaign_remote_runs WHERE workspace_id = ? AND attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone():
                raise CampaignPersistenceError("campaign_remote_run_already_launched")
            lease_key = f"action:{attempt.action_id}"
            lease = connection.execute(
                """
                UPDATE campaign_scheduler_leases SET expires_at = ?, heartbeat_at = ?
                WHERE lease_key = ? AND owner_id = ? AND generation = ?
                """,
                (
                    _iso(deferred_at),
                    _iso(deferred_at),
                    lease_key,
                    worker_id,
                    attempt.claim_generation,
                ),
            )
            if lease.rowcount != 1:
                raise LeaseLostError(LeaseLostError.code)
            cursor = connection.execute(
                """
                UPDATE campaign_attempts SET status = ?, claim_generation = 0,
                    lease_owner = NULL, lease_expires_at = NULL, heartbeat_at = NULL,
                    updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND status = ?
                  AND lease_owner = ? AND claim_generation = ?
                """,
                (
                    AttemptStatus.SCHEDULED.value,
                    _iso(deferred_at),
                    attempt.workspace_id,
                    attempt.attempt_id,
                    AttemptStatus.RUNNING.value,
                    worker_id,
                    attempt.claim_generation,
                ),
            )
            if cursor.rowcount != 1:
                raise ActionClaimConflictError(ActionClaimConflictError.code)
            connection.execute(
                """
                UPDATE campaign_actions SET status = ?, version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND action_id = ? AND status = ?
                """,
                (
                    ActionStatus.SCHEDULED.value,
                    _iso(deferred_at),
                    attempt.workspace_id,
                    attempt.action_id,
                    ActionStatus.RUNNING.value,
                ),
            )
            campaign_row = connection.execute(
                "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (attempt.workspace_id, attempt.campaign_id),
            ).fetchone()
            event_identity = f"capacity:{attempt.attempt_id}:{attempt.claim_generation}"
            self._insert_event(
                connection,
                CampaignEvent(
                    event_id=f"evt-{hashlib.sha256(event_identity.encode()).hexdigest()[:24]}",
                    workspace_id=attempt.workspace_id,
                    campaign_id=attempt.campaign_id,
                    sequence=self._next_event_sequence(
                        connection, attempt.workspace_id, attempt.campaign_id
                    ),
                    aggregate_version=int(campaign_row["version"]),
                    event_type="campaign:remote-capacity-blocked",
                    payload={
                        "action_id": attempt.action_id,
                        "attempt_id": attempt.attempt_id,
                        "claim_generation": attempt.claim_generation,
                        "reasons": list(reasons),
                    },
                    actor_id="campaign-controller",
                    credential_kind=CredentialKind.CONTROLLER,
                    correlation_id="worker-capacity-preflight",
                    idempotency_key=f"capacity-{attempt.attempt_id}-{attempt.claim_generation}",
                    created_at=deferred_at,
                ),
            )
            updated = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone()
        return self._attempt_from_row(updated)

    def update_remote_run(
        self,
        record: RemoteRunRecord,
        observation: RemoteObservation,
        *,
        metric_cursor: RemoteStreamCursor | None = None,
        log_cursor: RemoteStreamCursor | None = None,
        worker_id: str | None = None,
        lease_ttl: timedelta | None = None,
        now: datetime | None = None,
    ) -> RemoteRunRecord:
        """CAS-update observation and append-only cursors for the exact identity."""

        observed_at = now or utc_now()
        if observation.identity != record.identity:
            raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
        with self._connection(immediate=True) as connection:
            row = connection.execute(
                "SELECT * FROM campaign_remote_runs WHERE workspace_id = ? AND attempt_id = ?",
                (record.workspace_id, record.attempt_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError("campaign remote run not found")
            current = self._remote_run_from_row(row)
            if current.identity != record.identity or current.updated_at != record.updated_at:
                raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
            next_metric = metric_cursor or current.metric_cursor
            next_log = log_cursor or current.log_cursor
            if (
                next_metric.byte_offset < current.metric_cursor.byte_offset
                or next_log.byte_offset < current.log_cursor.byte_offset
            ):
                raise CampaignPersistenceError("campaign_remote_cursor_regression")
            if (worker_id is None) != (lease_ttl is None):
                raise ValueError("worker_id and lease_ttl must be provided together")
            if worker_id is not None and lease_ttl is not None:
                attempt_row = connection.execute(
                    self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                    (record.workspace_id, record.attempt_id),
                ).fetchone()
                if attempt_row is None:
                    raise RecordNotFoundError("campaign attempt not found")
                attempt = self._attempt_from_row(attempt_row)
                lease_key = f"action:{attempt.action_id}"
                expires_at = observed_at + lease_ttl
                lease = connection.execute(
                    """
                    UPDATE campaign_scheduler_leases SET expires_at = ?, heartbeat_at = ?
                    WHERE lease_key = ? AND owner_id = ? AND generation = ? AND expires_at > ?
                    """,
                    (
                        _iso(expires_at),
                        _iso(observed_at),
                        lease_key,
                        worker_id,
                        record.claim_generation,
                        _iso(observed_at),
                    ),
                )
                if lease.rowcount != 1:
                    raise LeaseLostError(LeaseLostError.code)
                attempt_cursor = connection.execute(
                    """
                    UPDATE campaign_attempts SET lease_expires_at = ?, heartbeat_at = ?, updated_at = ?
                    WHERE workspace_id = ? AND attempt_id = ? AND lease_owner = ?
                      AND claim_generation = ? AND status = ?
                    """,
                    (
                        _iso(expires_at),
                        _iso(observed_at),
                        _iso(observed_at),
                        record.workspace_id,
                        record.attempt_id,
                        worker_id,
                        record.claim_generation,
                        AttemptStatus.RUNNING.value,
                    ),
                )
                if attempt_cursor.rowcount != 1:
                    raise LeaseLostError(LeaseLostError.code)
            connection.execute(
                """
                UPDATE campaign_remote_runs SET state = ?, metric_cursor_json = ?,
                    log_cursor_json = ?, last_observation_json = ?, updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND updated_at = ?
                """,
                (
                    observation.state.value,
                    _json(next_metric.model_dump(mode="json")),
                    _json(next_log.model_dump(mode="json")),
                    _json(observation.model_dump(mode="json")),
                    _iso(observed_at),
                    record.workspace_id,
                    record.attempt_id,
                    _iso(record.updated_at),
                ),
            )
            updated = connection.execute(
                "SELECT * FROM campaign_remote_runs WHERE workspace_id = ? AND attempt_id = ?",
                (record.workspace_id, record.attempt_id),
            ).fetchone()
        return self._remote_run_from_row(updated)

    def schedule_action_under_leader(
        self,
        spec: ActionSpec,
        leader: LeaseRecord,
        *,
        expected_campaign_version: int,
        now: datetime | None = None,
    ) -> ActionAttempt:
        """Atomically reserve budget, insert action/attempt, update state, and emit."""

        self._require_initialized()
        scheduled_at = now or utc_now()
        action_id = f"action-{spec.action_key[:24]}"
        attempt_id = f"attempt-{spec.action_key[:24]}-1"
        with self._connection(immediate=True) as connection:
            self._require_leader(connection, leader, scheduled_at)
            existing = connection.execute(
                self._attempt_select() + " WHERE a.workspace_id = ? AND a.action_key = ?",
                (spec.workspace_id, spec.action_key),
            ).fetchone()
            if existing is not None:
                return self._attempt_from_row(existing)
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (spec.workspace_id, spec.campaign_id),
            ).fetchone()
            if campaign_row is None:
                raise RecordNotFoundError("campaign not found")
            campaign = self._campaign_from_row(campaign_row)
            if campaign.version != expected_campaign_version:
                raise RevisionConflictError(expected_campaign_version, campaign.version)
            if campaign.status != CampaignStatus.ACTIVE or campaign.active_action_id is not None:
                raise CampaignPersistenceError("campaign_not_schedulable")
            study_row = connection.execute(
                """
                SELECT * FROM campaign_studies
                WHERE workspace_id = ? AND campaign_id = ? AND study_id = ?
                """,
                (spec.workspace_id, spec.campaign_id, spec.study_id),
            ).fetchone()
            if study_row is None:
                raise RecordNotFoundError("campaign study not found")
            if int(study_row["current_stage_index"]) != spec.stage_index:
                raise CampaignPersistenceError("campaign_stage_cursor_mismatch")
            stage_plan = StagePlan.model_validate_json(study_row["stage_plan_json"])
            if spec.stage_index >= len(stage_plan.items):
                raise CampaignPersistenceError("campaign_stage_cursor_exhausted")
            item = stage_plan.items[spec.stage_index]
            if item.stage != spec.stage or item.disposition.value != "required":
                raise CampaignPersistenceError("campaign_stage_plan_mismatch")
            manifest_row = connection.execute(
                """
                SELECT manifest_json FROM campaign_manifest_revisions
                WHERE workspace_id = ? AND campaign_id = ? AND revision = ?
                """,
                (spec.workspace_id, spec.campaign_id, spec.manifest_revision),
            ).fetchone()
            if manifest_row is None:
                raise RecordNotFoundError("campaign manifest revision not found")
            manifest = CampaignManifest.model_validate_json(manifest_row["manifest_json"])
            base_limit = manifest.budget_limits.get(spec.budget_unit)
            if base_limit is None:
                raise CampaignPersistenceError("campaign_budget_unit_not_approved")
            totals = connection.execute(
                """
                SELECT COALESCE(SUM(reserved_delta), 0) AS reserved,
                       COALESCE(SUM(actual_delta), 0) AS actual,
                       COALESCE(SUM(limit_delta), 0) AS limit_delta
                FROM campaign_budget_ledger
                WHERE workspace_id = ? AND campaign_id = ? AND unit = ?
                """,
                (spec.workspace_id, spec.campaign_id, spec.budget_unit),
            ).fetchone()
            effective_limit = float(base_limit) + float(totals["limit_delta"])
            if (
                float(totals["reserved"]) + float(totals["actual"]) + spec.budget_reservation
                > effective_limit
            ):
                raise BudgetExceededError(BudgetExceededError.code)
            reservation = BudgetLedgerEntry(
                entry_id=f"budget-reserve-{action_id}",
                workspace_id=spec.workspace_id,
                campaign_id=spec.campaign_id,
                unit=spec.budget_unit,
                kind=BudgetEntryKind.RESERVE,
                reserved_delta=spec.budget_reservation,
                action_id=action_id,
                evidence={"action_key": spec.action_key},
                actor_id="campaign-controller",
                created_at=scheduled_at,
            )
            connection.execute(
                """
                INSERT INTO campaign_budget_ledger(
                    workspace_id, campaign_id, entry_id, unit, entry_kind,
                    reserved_delta, actual_delta, limit_delta, action_id,
                    evidence_json, actor_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?)
                """,
                (
                    reservation.workspace_id,
                    reservation.campaign_id,
                    reservation.entry_id,
                    reservation.unit,
                    reservation.kind.value,
                    reservation.reserved_delta,
                    action_id,
                    _json(reservation.evidence),
                    reservation.actor_id,
                    _iso(scheduled_at),
                ),
            )
            connection.execute(
                """
                INSERT INTO campaign_actions(
                    workspace_id, campaign_id, study_id, action_id, stage_index,
                    stage_kind, input_digest, candidate_digest, manifest_revision,
                    action_key, reservation_json, status, version, created_at, updated_at,
                    result_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    spec.workspace_id,
                    spec.campaign_id,
                    spec.study_id,
                    action_id,
                    spec.stage_index,
                    spec.stage.value,
                    spec.input_digest,
                    spec.candidate_digest,
                    spec.manifest_revision,
                    spec.action_key,
                    _json({"unit": spec.budget_unit, "amount": spec.budget_reservation}),
                    ActionStatus.SCHEDULED.value,
                    _iso(scheduled_at),
                    _iso(scheduled_at),
                    spec.result_key,
                ),
            )
            connection.execute(
                """
                INSERT INTO campaign_attempts(
                    workspace_id, action_id, attempt_id, attempt_number,
                    claim_generation, status, executor_json, created_at, updated_at
                ) VALUES (?, ?, ?, 1, 0, ?, ?, ?, ?)
                """,
                (
                    spec.workspace_id,
                    action_id,
                    attempt_id,
                    AttemptStatus.SCHEDULED.value,
                    _json(self._scheduled_executor_contract(spec, action_id, attempt_id)),
                    _iso(scheduled_at),
                    _iso(scheduled_at),
                ),
            )
            connection.execute(
                """
                UPDATE campaign_studies SET status = ?, version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND study_id = ?
                """,
                (
                    _study_status_for_stage(spec.stage).value,
                    _iso(scheduled_at),
                    spec.workspace_id,
                    spec.study_id,
                ),
            )
            cursor = connection.execute(
                """
                UPDATE campaigns SET active_study_id = ?, active_action_id = ?,
                    version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND campaign_id = ? AND version = ? AND status = ?
                """,
                (
                    spec.study_id,
                    action_id,
                    _iso(scheduled_at),
                    spec.workspace_id,
                    spec.campaign_id,
                    expected_campaign_version,
                    CampaignStatus.ACTIVE.value,
                ),
            )
            if cursor.rowcount != 1:
                raise RevisionConflictError(expected_campaign_version, campaign.version)
            event = CampaignEvent(
                event_id=f"evt-{hashlib.sha256(f'schedule:{action_id}'.encode()).hexdigest()[:24]}",
                workspace_id=spec.workspace_id,
                campaign_id=spec.campaign_id,
                sequence=self._next_event_sequence(connection, spec.workspace_id, spec.campaign_id),
                aggregate_version=campaign.version + 1,
                event_type="campaign:action-scheduled",
                payload={
                    "action_id": action_id,
                    "attempt_id": attempt_id,
                    "study_id": spec.study_id,
                    "stage": spec.stage.value,
                },
                actor_id="campaign-controller",
                credential_kind=CredentialKind.CONTROLLER,
                correlation_id=f"worker-{leader.owner_id}",
                idempotency_key=f"schedule-{spec.action_key[:32]}",
                created_at=scheduled_at,
            )
            self._insert_event(connection, event)
            row = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (spec.workspace_id, attempt_id),
            ).fetchone()
        return self._attempt_from_row(row)

    def validate_diagnostic_parent_binding(
        self,
        workspace_id: str,
        campaign_id: str,
        proposal_id: str,
        binding: Mapping[str, Any],
    ) -> None:
        """Verify the installed receipt starts at the diagnostic's evaluated parent."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT t.executor_json FROM autoresearch_proposal_controls c
                JOIN campaign_studies s ON s.workspace_id = c.workspace_id
                  AND s.campaign_id = c.campaign_id AND s.proposal_id = c.parent_proposal_id
                JOIN campaign_actions a ON a.workspace_id = s.workspace_id
                  AND a.campaign_id = s.campaign_id AND a.study_id = s.study_id
                JOIN campaign_attempts t ON t.workspace_id = a.workspace_id
                  AND t.action_id = a.action_id
                WHERE c.workspace_id = ? AND c.campaign_id = ? AND c.proposal_id = ?
                  AND c.role = 'diagnostic' AND a.stage_kind = 'development_evaluation'
                  AND a.status = 'completed' AND t.status = 'completed'
                """,
                (workspace_id, campaign_id, proposal_id),
            ).fetchall()
        executors = [json.loads(row["executor_json"]) for row in rows]
        digests = {
            executor.get("evaluated_model_digest")
            for executor in executors
            if executor.get("kind") == "ssh_remote"
            and executor.get("stage") == "development_evaluation"
        }
        if digests != {binding["parent_model_digest"]}:
            raise CampaignPersistenceError("campaign_diagnostic_parent_checkpoint_mismatch")

    @staticmethod
    def _scheduled_executor_contract(
        spec: ActionSpec, action_id: str, attempt_id: str
    ) -> dict[str, Any]:
        """Finalize attempt-bound immutable executor data after deterministic IDs exist."""

        executor = {
            "kind": spec.executor_kind,
            **spec.executor_config,
            **({"steps": spec.fake_steps} if spec.executor_kind == "fake" else {}),
        }
        return CampaignRuntimeRepository._attempt_bound_executor_contract(
            executor,
            workspace_id=spec.workspace_id,
            campaign_id=spec.campaign_id,
            study_id=spec.study_id,
            action_id=action_id,
            attempt_id=attempt_id,
            candidate_digest=spec.candidate_digest,
        )

    @staticmethod
    def _attempt_bound_executor_contract(
        executor: dict[str, Any],
        *,
        workspace_id: str,
        campaign_id: str,
        study_id: str,
        action_id: str,
        attempt_id: str,
        candidate_digest: str,
    ) -> dict[str, Any]:
        """Regenerate attempt-bound context identity for scheduling and every retry."""

        executor = dict(executor)
        if (
            executor.get("kind") == "ssh_remote"
            and executor.get("stage") == StageKind.DEVELOPMENT_EVALUATION.value
        ):
            binding = executor["evaluation_binding"]
            context = AutoResearchEvaluationContext(
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                study_id=study_id,
                action_id=action_id,
                attempt_id=attempt_id,
                candidate_digest=candidate_digest,
                evaluation_suite_id=binding["evaluation_suite_id"],
                evaluation_code_digest=binding["evaluation_code_digest"],
                dataset_version_id=binding["dataset_version_id"],
                dataset_content_digest=binding["dataset_content_digest"],
                evaluated_model_manifest_digest=executor["evaluated_model_digest"],
            )
            executor["evaluation_context_sha256"] = hashlib.sha256(
                evaluation_context_bytes(context)
            ).hexdigest()
        if (
            executor.get("kind") == "ssh_remote"
            and executor.get("stage") == StageKind.CONTRACT_EVALUATION.value
        ):
            recipe = AutoResearchDiagnosticRecipe.model_validate(executor["diagnostic_recipe"])
            contract = executor["diagnostic_contract"]
            request = AutoResearchDiagnosticRequest(
                workspace_id=workspace_id,
                campaign_id=campaign_id,
                proposal_id=executor["diagnostic_proposal_id"],
                study_id=study_id,
                action_id=action_id,
                attempt_id=attempt_id,
                recipe=recipe,
                recipe_digest=executor["recipe_digest"],
                runner_id=contract["runner_id"],
                runner_version=contract["runner_version"],
                input_binding=executor.get("diagnostic_input_binding"),
            )
            executor["diagnostic_request_sha256"] = hashlib.sha256(
                diagnostic_request_bytes(request)
            ).hexdigest()
        return executor

    def claim_next_action(
        self,
        leader: LeaseRecord,
        *,
        ttl: timedelta,
        now: datetime | None = None,
    ) -> ActionAttempt | None:
        """Claim one scheduled action with a monotonic action fencing generation."""

        claimed_at = now or utc_now()
        expires_at = claimed_at + ttl
        with self._connection(immediate=True) as connection:
            self._require_leader(connection, leader, claimed_at)
            row = connection.execute(
                self._attempt_select()
                + """
                  JOIN campaigns c ON c.workspace_id = a.workspace_id AND c.campaign_id = a.campaign_id
                  WHERE a.status = ? AND t.status = ? AND c.status = ?
                  ORDER BY a.created_at, a.action_id LIMIT 1
                  """,
                (
                    ActionStatus.SCHEDULED.value,
                    AttemptStatus.SCHEDULED.value,
                    CampaignStatus.ACTIVE.value,
                ),
            ).fetchone()
            if row is None:
                return None
            lease_key = f"action:{row['action_id']}"
            lease = connection.execute(
                "SELECT * FROM campaign_scheduler_leases WHERE lease_key = ?",
                (lease_key,),
            ).fetchone()
            if lease is None:
                generation = 1
                connection.execute(
                    """
                    INSERT INTO campaign_scheduler_leases(
                        lease_key, owner_id, generation, expires_at, heartbeat_at
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (lease_key, leader.owner_id, generation, _iso(expires_at), _iso(claimed_at)),
                )
            elif _dt(lease["expires_at"]) <= claimed_at:
                generation = int(lease["generation"]) + 1
                connection.execute(
                    """
                    UPDATE campaign_scheduler_leases
                    SET owner_id = ?, generation = ?, expires_at = ?, heartbeat_at = ?
                    WHERE lease_key = ?
                    """,
                    (leader.owner_id, generation, _iso(expires_at), _iso(claimed_at), lease_key),
                )
            else:
                raise LeaseBusyError(LeaseBusyError.code)
            attempt_cursor = connection.execute(
                """
                UPDATE campaign_attempts SET status = ?, claim_generation = ?,
                    lease_owner = ?, lease_expires_at = ?, heartbeat_at = ?, updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND status = ? AND claim_generation = 0
                """,
                (
                    AttemptStatus.RUNNING.value,
                    generation,
                    leader.owner_id,
                    _iso(expires_at),
                    _iso(claimed_at),
                    _iso(claimed_at),
                    row["workspace_id"],
                    row["attempt_id"],
                    AttemptStatus.SCHEDULED.value,
                ),
            )
            if attempt_cursor.rowcount != 1:
                raise ActionClaimConflictError(ActionClaimConflictError.code)
            connection.execute(
                """
                UPDATE campaign_actions SET status = ?, version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND action_id = ? AND status = ?
                """,
                (
                    ActionStatus.RUNNING.value,
                    _iso(claimed_at),
                    row["workspace_id"],
                    row["action_id"],
                    ActionStatus.SCHEDULED.value,
                ),
            )
            campaign_row = connection.execute(
                "SELECT version, campaign_id FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (row["workspace_id"], row["campaign_id"]),
            ).fetchone()
            claim_identity = f"claim:{row['attempt_id']}:{generation}"
            self._insert_event(
                connection,
                CampaignEvent(
                    event_id=f"evt-{hashlib.sha256(claim_identity.encode()).hexdigest()[:24]}",
                    workspace_id=row["workspace_id"],
                    campaign_id=row["campaign_id"],
                    sequence=self._next_event_sequence(
                        connection, row["workspace_id"], row["campaign_id"]
                    ),
                    aggregate_version=int(campaign_row["version"]),
                    event_type="campaign:action-claimed",
                    payload={
                        "action_id": row["action_id"],
                        "attempt_id": row["attempt_id"],
                        "claim_generation": generation,
                    },
                    actor_id="campaign-controller",
                    credential_kind=CredentialKind.CONTROLLER,
                    correlation_id=f"worker-{leader.owner_id}",
                    idempotency_key=f"claim-{row['attempt_id']}-{generation}",
                    created_at=claimed_at,
                ),
            )
            claimed = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (row["workspace_id"], row["attempt_id"]),
            ).fetchone()
        return self._attempt_from_row(claimed)

    def list_unfinished_attempts(self) -> list[ActionAttempt]:
        self._require_initialized()
        with self._connection() as connection:
            rows = connection.execute(
                self._attempt_select()
                + " WHERE t.status IN (?, ?) ORDER BY t.updated_at, t.attempt_id",
                (AttemptStatus.RUNNING.value, AttemptStatus.UNKNOWN.value),
            ).fetchall()
        return [self._attempt_from_row(row) for row in rows]

    def mark_expired_unknown(self, attempt: ActionAttempt, *, now: datetime) -> ActionAttempt:
        """Preserve uncertain work and its reservation instead of retrying it."""

        if attempt.lease_expires_at is None or attempt.lease_expires_at > now:
            return attempt
        with self._connection(immediate=True) as connection:
            cursor = connection.execute(
                """
                UPDATE campaign_attempts SET status = ?, updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND status = ?
                """,
                (
                    AttemptStatus.UNKNOWN.value,
                    _iso(now),
                    attempt.workspace_id,
                    attempt.attempt_id,
                    AttemptStatus.RUNNING.value,
                ),
            )
            if cursor.rowcount == 1:
                connection.execute(
                    """
                    UPDATE campaign_actions SET status = ?, version = version + 1, updated_at = ?
                    WHERE workspace_id = ? AND action_id = ? AND status = ?
                    """,
                    (
                        ActionStatus.UNKNOWN.value,
                        _iso(now),
                        attempt.workspace_id,
                        attempt.action_id,
                        ActionStatus.RUNNING.value,
                    ),
                )
                campaign_row = connection.execute(
                    "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                    (attempt.workspace_id, attempt.campaign_id),
                ).fetchone()
                self._insert_event(
                    connection,
                    CampaignEvent(
                        event_id=f"evt-{hashlib.sha256(f'unknown:{attempt.attempt_id}'.encode()).hexdigest()[:24]}",
                        workspace_id=attempt.workspace_id,
                        campaign_id=attempt.campaign_id,
                        sequence=self._next_event_sequence(
                            connection, attempt.workspace_id, attempt.campaign_id
                        ),
                        aggregate_version=int(campaign_row["version"]),
                        event_type="campaign:action-unknown",
                        payload={
                            "action_id": attempt.action_id,
                            "attempt_id": attempt.attempt_id,
                        },
                        actor_id="campaign-controller",
                        credential_kind=CredentialKind.CONTROLLER,
                        correlation_id="worker-reconciliation",
                        idempotency_key=f"unknown-{attempt.attempt_id}",
                        created_at=now,
                    ),
                )
            updated = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (attempt.workspace_id, attempt.attempt_id),
            ).fetchone()
        return self._attempt_from_row(updated)

    def reconcile_cancellation_under_leader(
        self,
        leader: LeaseRecord,
        seal_unstarted: Callable[[ActionAttempt], tuple[SealedActionResult, str]],
        *,
        now: datetime | None = None,
    ) -> str | None:
        """Drain one cancellation without launching or abandoning uncertain work.

        A never-claimed attempt receives a fence and a verified controller receipt
        in the same transaction as settlement. A failed seal leaves it unclaimed.
        The current attempt must be unclaimed; sealed, settled predecessors may
        prove a retry. Uncertain current work requires executor reconciliation.
        """
        settled_at = now or utc_now()
        terminal = ("completed", "failed", "force_stopped", "cancelled")
        terminal_studies = (
            "completed",
            "promoted",
            "rejected",
            "final_rejected",
            "execution_failed",
            "abandoned",
            "cancelled",
        )
        with self._connection(immediate=True) as connection:
            self._require_leader(connection, leader, settled_at)
            campaigns = connection.execute(
                "SELECT * FROM campaigns WHERE status = ? ORDER BY updated_at, campaign_id",
                (CampaignStatus.CANCELLING.value,),
            ).fetchall()
            for campaign_row in campaigns:
                campaign = self._campaign_from_row(campaign_row)
                key = (campaign.workspace_id, campaign.campaign_id)
                actions = connection.execute(
                    "SELECT * FROM campaign_actions WHERE workspace_id = ? AND campaign_id = ? "
                    "AND status NOT IN (?, ?, ?, ?)",
                    (*key, *terminal),
                ).fetchall()
                attempts = connection.execute(
                    self._attempt_select() + " WHERE a.workspace_id = ? AND a.campaign_id = ? "
                    "AND t.status NOT IN (?, ?, ?, ?)",
                    (*key, *terminal),
                ).fetchall()
                if actions or attempts:
                    if len(actions) != 1 or len(attempts) != 1:
                        continue
                    action = actions[0]
                    attempt = self._attempt_from_row(attempts[0])
                    if (
                        action["action_id"] != attempt.action_id
                        or action["status"] != ActionStatus.SCHEDULED.value
                        or attempt.status != AttemptStatus.SCHEDULED
                        or attempt.claim_generation != 0
                        or attempt.lease_owner is not None
                        or attempt.lease_expires_at is not None
                        or attempt.heartbeat_at is not None
                        or attempt.sealed_result_uri is not None
                    ):
                        continue
                    recorded = connection.execute(
                        "SELECT 1 FROM campaign_remote_runs "
                        "WHERE workspace_id = ? AND attempt_id = ? "
                        "UNION ALL SELECT 1 FROM campaign_attempts "
                        "WHERE workspace_id = ? AND attempt_id = ? AND result_json IS NOT NULL",
                        (attempt.workspace_id, attempt.attempt_id) * 2,
                    ).fetchone()
                    if recorded is not None:
                        continue
                    reservation = json.loads(action["reservation_json"])
                    previous = connection.execute(
                        "SELECT * FROM campaign_attempts WHERE workspace_id = ? AND action_id = ? "
                        "AND attempt_id != ? ORDER BY attempt_number",
                        (attempt.workspace_id, attempt.action_id, attempt.attempt_id),
                    ).fetchall()
                    if len(previous) != attempt.attempt_number - 1:
                        continue
                    history_valid = True
                    for number, prior in enumerate(previous, start=1):
                        try:
                            manifest = SealedActionResult.model_validate_json(prior["result_json"])
                            if (
                                prior["attempt_number"] != number
                                or prior["status"] not in {"failed", "cancelled", "force_stopped"}
                                or manifest.outcome != prior["status"]
                                or manifest.workspace_id != attempt.workspace_id
                                or manifest.campaign_id != attempt.campaign_id
                                or manifest.study_id != attempt.study_id
                                or manifest.action_id != attempt.action_id
                                or manifest.attempt_id != prior["attempt_id"]
                                or manifest.claim_generation != prior["claim_generation"]
                                or manifest.manifest_revision != attempt.manifest_revision
                                or manifest.candidate_digest != attempt.candidate_digest
                                or manifest.input_digest != attempt.input_digest
                            ):
                                raise ValueError("prior attempt identity mismatch")
                            suffix = "" if number == 1 else f"-attempt-{number}"
                            settlement = connection.execute(
                                "SELECT * FROM campaign_budget_ledger WHERE workspace_id = ? "
                                "AND campaign_id = ? AND entry_id = ? AND action_id = ?",
                                (
                                    *key,
                                    f"budget-terminal-{attempt.action_id}{suffix}",
                                    attempt.action_id,
                                ),
                            ).fetchone()
                            if settlement is None:
                                raise ValueError("prior attempt settlement missing")
                            evidence = json.loads(settlement["evidence_json"])
                            reference = evidence.get("seal_uri")
                            if (
                                settlement["entry_kind"] != BudgetEntryKind.SETTLE.value
                                or settlement["unit"] != reservation["unit"]
                                or not math.isclose(
                                    float(settlement["reserved_delta"]),
                                    -float(reservation["amount"]),
                                    abs_tol=1e-9,
                                )
                                or not any(
                                    math.isclose(
                                        float(settlement["actual_delta"]), charge, abs_tol=1e-9
                                    )
                                    for charge in (
                                        _settlement_actual_cost(
                                            unit=reservation["unit"],
                                            reservation_amount=float(reservation["amount"]),
                                            manifest=manifest,
                                        ),
                                        # Older terminal settlement charged the full reservation.
                                        # Preserve that booking, never normalize historical usage.
                                        float(reservation["amount"]),
                                    )
                                )
                                or not isinstance(reference, str)
                                or not reference
                                or evidence.get("outcome") != manifest.outcome
                                or evidence.get("resource_usage")
                                != [
                                    item.model_dump(mode="json") for item in manifest.resource_usage
                                ]
                            ):
                                raise ValueError("prior attempt settlement mismatch")
                            for output in manifest.outputs:
                                artifact_id = f"artifact-{hashlib.sha256(f'{manifest.attempt_id}:{output.path}'.encode()).hexdigest()[:24]}"
                                artifact = connection.execute(
                                    "SELECT * FROM campaign_artifacts WHERE workspace_id = ? "
                                    "AND campaign_id = ? AND artifact_id = ?",
                                    (*key, artifact_id),
                                ).fetchone()
                                if (
                                    artifact is None
                                    or not artifact["sealed"]
                                    or not artifact["valid"]
                                    or artifact["producer_action_id"] != attempt.action_id
                                    or artifact["uri"]
                                    != _artifact_reference(reference, output.path)
                                    or artifact["sha256"] != output.sha256
                                    or artifact["size_bytes"] != output.size_bytes
                                    or artifact["schema_name"] != output.schema_name
                                ):
                                    raise ValueError("prior attempt artifact mismatch")
                        except (TypeError, ValueError):
                            history_valid = False
                            break
                    if not history_valid:
                        continue
                    lease_key = f"action:{attempt.action_id}"
                    old_lease = connection.execute(
                        "SELECT * FROM campaign_scheduler_leases WHERE lease_key = ?",
                        (lease_key,),
                    ).fetchone()
                    generation = 1
                    if old_lease is not None:
                        # Capacity preflight can return a claim to generation zero.
                        # Its exact deferral, or the settled predecessor of an unclaimed
                        # retry, must explain the expired fence before advancing it.
                        last_event = connection.execute(
                            "SELECT * FROM campaign_events WHERE workspace_id = ? "
                            "AND campaign_id = ? AND json_extract(payload_json, '$.attempt_id') = ? "
                            "ORDER BY cursor DESC LIMIT 1",
                            (*key, attempt.attempt_id),
                        ).fetchone()
                        if (
                            _dt(old_lease["expires_at"]) > settled_at
                            or old_lease["expires_at"] != old_lease["heartbeat_at"]
                        ):
                            continue
                        deferred = json.loads(last_event["payload_json"]) if last_event else {}
                        deferral_proven = (
                            last_event is not None
                            and last_event["event_type"] == "campaign:remote-capacity-blocked"
                            and last_event["credential_kind"] == CredentialKind.CONTROLLER.value
                            and last_event["created_at"] == old_lease["heartbeat_at"]
                            and deferred.get("action_id") == attempt.action_id
                            and deferred.get("claim_generation") == old_lease["generation"]
                        )
                        prior_settlement_proven = bool(previous) and (
                            previous[-1]["claim_generation"] == old_lease["generation"]
                            and previous[-1]["lease_owner"] == old_lease["owner_id"]
                            and previous[-1]["updated_at"] == old_lease["heartbeat_at"]
                        )
                        if not deferral_proven and not prior_settlement_proven:
                            continue
                        generation = int(old_lease["generation"]) + 1
                    elif previous:
                        # A settled predecessor must leave its exact expired action fence.
                        continue
                    reserved = connection.execute(
                        "SELECT COALESCE(SUM(reserved_delta), 0) FROM campaign_budget_ledger "
                        "WHERE workspace_id = ? AND campaign_id = ? AND action_id = ? AND unit = ?",
                        (*key, attempt.action_id, reservation["unit"]),
                    ).fetchone()[0]
                    if not math.isclose(
                        float(reserved), float(reservation["amount"]), abs_tol=1e-9
                    ):
                        continue
                    connection.execute(
                        "INSERT INTO campaign_scheduler_leases "
                        "(lease_key, owner_id, generation, expires_at, heartbeat_at) VALUES (?, ?, ?, ?, ?) "
                        "ON CONFLICT(lease_key) DO UPDATE SET owner_id = excluded.owner_id, "
                        "generation = excluded.generation, expires_at = excluded.expires_at, "
                        "heartbeat_at = excluded.heartbeat_at",
                        (
                            lease_key,
                            leader.owner_id,
                            generation,
                            _iso(leader.expires_at),
                            _iso(settled_at),
                        ),
                    )
                    connection.execute(
                        "UPDATE campaign_attempts SET status = ?, claim_generation = ?, "
                        "lease_owner = ?, lease_expires_at = ?, heartbeat_at = ? "
                        "WHERE workspace_id = ? AND attempt_id = ?",
                        (
                            AttemptStatus.RUNNING.value,
                            generation,
                            leader.owner_id,
                            _iso(leader.expires_at),
                            _iso(settled_at),
                            attempt.workspace_id,
                            attempt.attempt_id,
                        ),
                    )
                    claimed = self._attempt_from_row(
                        connection.execute(
                            self._attempt_select()
                            + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                            (attempt.workspace_id, attempt.attempt_id),
                        ).fetchone()
                    )
                    manifest, reference = seal_unstarted(claimed)
                    if (
                        manifest.outcome != "cancelled"
                        or manifest.exit_reason != "campaign_cancelled_before_launch"
                        or manifest.resource_usage
                    ):
                        raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
                    self._settle_terminal_in_transaction(
                        connection, manifest, reference, worker_id=leader.owner_id, now=settled_at
                    )
                else:
                    # Unknown reservations require accounting review, never a blanket release.
                    reservations = connection.execute(
                        "SELECT SUM(reserved_delta) FROM campaign_budget_ledger "
                        "WHERE workspace_id = ? AND campaign_id = ? GROUP BY unit",
                        key,
                    ).fetchall()
                    if any(
                        not math.isclose(float(row[0]), 0, abs_tol=1e-9) for row in reservations
                    ):
                        continue
                    connection.execute(
                        "UPDATE campaigns SET status = ?, active_action_id = NULL, "
                        "active_study_id = NULL, version = version + 1, updated_at = ? "
                        "WHERE workspace_id = ? AND campaign_id = ?",
                        (CampaignStatus.CANCELLED.value, _iso(settled_at), *key),
                    )
                    self._insert_event(
                        connection,
                        CampaignEvent(
                            event_id=f"evt-{hashlib.sha256(f'cancel:{key}:{campaign.version}'.encode()).hexdigest()[:24]}",
                            workspace_id=campaign.workspace_id,
                            campaign_id=campaign.campaign_id,
                            sequence=self._next_event_sequence(connection, *key),
                            aggregate_version=campaign.version + 1,
                            event_type="campaign:cancelled",
                            payload={"reason": "no_unfinished_execution"},
                            actor_id="campaign-controller",
                            credential_kind=CredentialKind.CONTROLLER,
                            correlation_id=f"worker-{leader.owner_id}",
                            idempotency_key=f"cancel-settled-{campaign.version}",
                            created_at=settled_at,
                        ),
                    )
                connection.execute(
                    "UPDATE campaign_studies SET status = ?, version = version + 1, updated_at = ? "
                    "WHERE workspace_id = ? AND campaign_id = ? "
                    "AND status NOT IN (?, ?, ?, ?, ?, ?, ?)",
                    (StudyStatus.CANCELLED.value, _iso(settled_at), *key, *terminal_studies),
                )
                return "cancelled"
        return None

    def settle_terminal_from_seal(
        self,
        manifest: SealedActionResult,
        sealed_directory: Path | str,
        *,
        worker_id: str,
        now: datetime | None = None,
    ) -> RuntimeCompletion:
        """Atomically preserve terminal evidence, settle budget, and release the action."""

        with self._connection(immediate=True) as connection:
            return self._settle_terminal_in_transaction(
                connection, manifest, sealed_directory, worker_id=worker_id, now=now
            )

    def _settle_terminal_in_transaction(
        self,
        connection: sqlite3.Connection,
        manifest: SealedActionResult,
        sealed_directory: Path | str,
        *,
        worker_id: str,
        now: datetime | None = None,
    ) -> RuntimeCompletion:
        """Atomically preserve terminal evidence, settle budget, and release the action."""

        settled_at = now or utc_now()
        if manifest.outcome == "completed":
            raise ValueError("terminal settlement cannot accept a completed manifest")
        status_map = {
            "failed": (AttemptStatus.FAILED, ActionStatus.FAILED),
            "cancelled": (AttemptStatus.CANCELLED, ActionStatus.CANCELLED),
            "force_stopped": (AttemptStatus.FORCE_STOPPED, ActionStatus.FORCE_STOPPED),
        }
        attempt_status, action_status = status_map[manifest.outcome]
        row = connection.execute(
            self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
            (manifest.workspace_id, manifest.attempt_id),
        ).fetchone()
        if row is None:
            raise RecordNotFoundError("campaign attempt not found")
        attempt = self._attempt_from_row(row)
        expected = (
            attempt.workspace_id,
            attempt.campaign_id,
            attempt.study_id,
            attempt.action_id,
            attempt.attempt_id,
            attempt.manifest_revision,
            attempt.candidate_digest,
            attempt.input_digest,
            attempt.claim_generation,
        )
        actual = (
            manifest.workspace_id,
            manifest.campaign_id,
            manifest.study_id,
            manifest.action_id,
            manifest.attempt_id,
            manifest.manifest_revision,
            manifest.candidate_digest,
            manifest.input_digest,
            manifest.claim_generation,
        )
        if actual != expected:
            raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
        if attempt.status == attempt_status:
            event_row = connection.execute(
                """
                SELECT * FROM campaign_events
                WHERE workspace_id = ? AND campaign_id = ?
                  AND json_extract(payload_json, '$.attempt_id') = ?
                ORDER BY cursor DESC LIMIT 1
                """,
                (manifest.workspace_id, manifest.campaign_id, manifest.attempt_id),
            ).fetchone()
            campaign_row = connection.execute(
                "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (manifest.workspace_id, manifest.campaign_id),
            ).fetchone()
            return RuntimeCompletion(
                attempt,
                int(campaign_row["version"]),
                self._event_from_row(event_row),
                replayed=True,
            )
        if attempt.status not in {AttemptStatus.RUNNING, AttemptStatus.UNKNOWN}:
            raise ActionClaimConflictError(ActionClaimConflictError.code)
        lease = connection.execute(
            """
            SELECT 1 FROM campaign_scheduler_leases
            WHERE lease_key = ? AND owner_id = ? AND generation = ? AND expires_at > ?
            """,
            (
                f"action:{manifest.action_id}",
                worker_id,
                manifest.claim_generation,
                _iso(settled_at),
            ),
        ).fetchone()
        if attempt.lease_owner != worker_id or lease is None:
            raise LeaseLostError(LeaseLostError.code)
        action_row = connection.execute(
            "SELECT * FROM campaign_actions WHERE workspace_id = ? AND action_id = ?",
            (manifest.workspace_id, manifest.action_id),
        ).fetchone()
        reservation = json.loads(action_row["reservation_json"])
        actual_cost = _settlement_actual_cost(
            unit=reservation["unit"],
            reservation_amount=float(reservation["amount"]),
            manifest=manifest,
        )
        for output in manifest.outputs:
            artifact_id = f"artifact-{hashlib.sha256(f'{manifest.attempt_id}:{output.path}'.encode()).hexdigest()[:24]}"
            connection.execute(
                """
                INSERT OR IGNORE INTO campaign_artifacts(
                    workspace_id, campaign_id, artifact_id, producer_action_id,
                    uri, sha256, size_bytes, schema_name, sealed, valid,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
                """,
                (
                    manifest.workspace_id,
                    manifest.campaign_id,
                    artifact_id,
                    manifest.action_id,
                    _artifact_reference(sealed_directory, output.path),
                    output.sha256,
                    output.size_bytes,
                    output.schema_name,
                    _json(
                        {
                            "attempt_id": manifest.attempt_id,
                            "outcome": manifest.outcome,
                        }
                    ),
                    _iso(settled_at),
                ),
            )
        connection.execute(
            """
            INSERT OR IGNORE INTO campaign_budget_ledger(
                workspace_id, campaign_id, entry_id, unit, entry_kind,
                reserved_delta, actual_delta, limit_delta, action_id,
                evidence_json, actor_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
            """,
            (
                manifest.workspace_id,
                manifest.campaign_id,
                (
                    f"budget-terminal-{manifest.action_id}"
                    if attempt.attempt_number == 1
                    else f"budget-terminal-{manifest.action_id}-attempt-{attempt.attempt_number}"
                ),
                reservation["unit"],
                BudgetEntryKind.SETTLE.value,
                -float(reservation["amount"]),
                actual_cost,
                manifest.action_id,
                _json(
                    {
                        "seal_uri": str(sealed_directory),
                        "outcome": manifest.outcome,
                        "resource_usage": [
                            item.model_dump(mode="json") for item in manifest.resource_usage
                        ],
                    }
                ),
                "campaign-controller",
                _iso(settled_at),
            ),
        )
        connection.execute(
            """
            UPDATE campaign_attempts SET status = ?, result_json = ?, updated_at = ?
            WHERE workspace_id = ? AND attempt_id = ? AND claim_generation = ?
            """,
            (
                attempt_status.value,
                _json(manifest.model_dump(mode="json")),
                _iso(settled_at),
                manifest.workspace_id,
                manifest.attempt_id,
                manifest.claim_generation,
            ),
        )
        connection.execute(
            """
            UPDATE campaign_actions SET status = ?, sealed_result_uri = ?,
                version = version + 1, updated_at = ?
            WHERE workspace_id = ? AND action_id = ?
            """,
            (
                action_status.value,
                str(sealed_directory),
                _iso(settled_at),
                manifest.workspace_id,
                manifest.action_id,
            ),
        )
        campaign_row = connection.execute(
            "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
            (manifest.workspace_id, manifest.campaign_id),
        ).fetchone()
        campaign = self._campaign_from_row(campaign_row)
        cancellation_settled = campaign.status == CampaignStatus.CANCELLING
        study_status = (
            StudyStatus.CANCELLED
            if cancellation_settled or manifest.outcome != "failed"
            else StudyStatus.EXECUTION_FAILED
        )
        connection.execute(
            """
            UPDATE campaign_studies SET status = ?, version = version + 1, updated_at = ?
            WHERE workspace_id = ? AND study_id = ?
            """,
            (
                study_status.value,
                _iso(settled_at),
                manifest.workspace_id,
                manifest.study_id,
            ),
        )
        next_campaign_status = CampaignStatus.CANCELLED if cancellation_settled else campaign.status
        connection.execute(
            """
            UPDATE campaigns SET status = ?, active_action_id = NULL,
                active_study_id = NULL, version = version + 1, updated_at = ?
            WHERE workspace_id = ? AND campaign_id = ? AND version = ?
            """,
            (
                next_campaign_status.value,
                _iso(settled_at),
                manifest.workspace_id,
                manifest.campaign_id,
                campaign.version,
            ),
        )
        connection.execute(
            """
            UPDATE campaign_scheduler_leases SET expires_at = ?, heartbeat_at = ?
            WHERE lease_key = ? AND generation = ?
            """,
            (
                _iso(settled_at),
                _iso(settled_at),
                f"action:{manifest.action_id}",
                manifest.claim_generation,
            ),
        )
        event_type = (
            "campaign:cancelled"
            if cancellation_settled
            else f"campaign:action-{manifest.outcome.replace('_', '-')}"
        )
        event = CampaignEvent(
            event_id=f"evt-{hashlib.sha256(f'terminal:{manifest.attempt_id}:{manifest.outcome}'.encode()).hexdigest()[:24]}",
            workspace_id=manifest.workspace_id,
            campaign_id=manifest.campaign_id,
            sequence=self._next_event_sequence(
                connection, manifest.workspace_id, manifest.campaign_id
            ),
            aggregate_version=campaign.version + 1,
            event_type=event_type,
            payload={
                "action_id": manifest.action_id,
                "attempt_id": manifest.attempt_id,
                "study_id": manifest.study_id,
                "stage": attempt.stage.value,
                "outcome": manifest.outcome,
                "exit_reason": manifest.exit_reason,
                "failure_class": (manifest.failure_class.value if manifest.failure_class else None),
            },
            actor_id="campaign-controller",
            credential_kind=CredentialKind.CONTROLLER,
            correlation_id=f"worker-{worker_id}",
            idempotency_key=f"terminal-{manifest.attempt_id}-{manifest.outcome}",
            created_at=settled_at,
        )
        self._insert_event(connection, event)
        updated = connection.execute(
            self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
            (manifest.workspace_id, manifest.attempt_id),
        ).fetchone()
        return RuntimeCompletion(self._attempt_from_row(updated), campaign.version + 1, event)

    @staticmethod
    def _register_generated_dataset_in_transaction(
        connection: sqlite3.Connection,
        attempt: ActionAttempt,
        dataset: DatasetSpec,
        version: DatasetVersionSpec,
    ) -> None:
        """Register one remote DATA_BUILD result in the same completion transaction."""

        if (
            attempt.stage != StageKind.DATA_BUILD
            or dataset.workspace_id != attempt.workspace_id
            or version.workspace_id != attempt.workspace_id
            or version.project_id != dataset.project_id
            or version.dataset_id != dataset.dataset_id
            or version.metadata.get("producer_action_id") != attempt.action_id
            or version.metadata.get("producer_attempt_id") != attempt.attempt_id
            or version.metadata.get("producer_study_id") != attempt.study_id
        ):
            raise CampaignPersistenceError("campaign_generated_dataset_identity_invalid")
        project = connection.execute(
            "SELECT 1 FROM ledger_projects WHERE workspace_id = ? AND project_id = ?",
            (dataset.workspace_id, dataset.project_id),
        ).fetchone()
        if project is None:
            raise RecordNotFoundError("ledger project not found")

        dataset_digest = canonical_hash(dataset.model_dump(mode="json", exclude={"created_at"}))
        existing_dataset = connection.execute(
            """
            SELECT identity_digest FROM ledger_datasets
            WHERE workspace_id = ? AND project_id = ? AND dataset_id = ?
            """,
            (dataset.workspace_id, dataset.project_id, dataset.dataset_id),
        ).fetchone()
        if existing_dataset is not None and existing_dataset["identity_digest"] != dataset_digest:
            raise CampaignPersistenceError("campaign_generated_dataset_conflict")
        if existing_dataset is None:
            connection.execute(
                """
                INSERT INTO ledger_datasets(
                    workspace_id, project_id, dataset_id, display_name, task_type,
                    metadata_json, identity_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset.workspace_id,
                    dataset.project_id,
                    dataset.dataset_id,
                    dataset.display_name,
                    dataset.task_type,
                    _json(dataset.metadata),
                    dataset_digest,
                    _iso(dataset.created_at),
                ),
            )

        version_digest = canonical_hash(version.model_dump(mode="json", exclude={"created_at"}))
        existing_version = connection.execute(
            """
            SELECT identity_digest FROM ledger_dataset_versions
            WHERE workspace_id = ? AND project_id = ? AND dataset_version_id = ?
            """,
            (version.workspace_id, version.project_id, version.dataset_version_id),
        ).fetchone()
        if existing_version is not None and existing_version["identity_digest"] != version_digest:
            raise CampaignPersistenceError("campaign_generated_dataset_version_conflict")
        if existing_version is None:
            connection.execute(
                """
                INSERT INTO ledger_dataset_versions(
                    workspace_id, project_id, dataset_id, dataset_version_id, source_uri,
                    content_digest, split_manifest_json, row_counts_json, metadata_json,
                    identity_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version.workspace_id,
                    version.project_id,
                    version.dataset_id,
                    version.dataset_version_id,
                    version.source_uri,
                    version.content_digest,
                    _json(version.split_manifest),
                    _json(version.row_counts),
                    _json(version.metadata),
                    version_digest,
                    _iso(version.created_at),
                ),
            )

    def complete_from_seal(
        self,
        manifest: SealedActionResult,
        sealed_directory: Path | str,
        *,
        worker_id: str,
        reconcile: bool = False,
        artifact_metadata_by_path: Mapping[str, Mapping[str, Any]] | None = None,
        dataset_spec: DatasetSpec | None = None,
        dataset_version_spec: DatasetVersionSpec | None = None,
        now: datetime | None = None,
    ) -> RuntimeCompletion:
        """Register artifacts, settle budget, and advance state exactly once."""

        completed_at = now or utc_now()
        with self._connection(immediate=True) as connection:
            row = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (manifest.workspace_id, manifest.attempt_id),
            ).fetchone()
            if row is None:
                raise RecordNotFoundError("campaign attempt not found")
            attempt = self._attempt_from_row(row)
            expected = (
                attempt.workspace_id,
                attempt.campaign_id,
                attempt.study_id,
                attempt.action_id,
                attempt.attempt_id,
                attempt.manifest_revision,
                attempt.candidate_digest,
                attempt.input_digest,
                attempt.claim_generation,
            )
            actual = (
                manifest.workspace_id,
                manifest.campaign_id,
                manifest.study_id,
                manifest.action_id,
                manifest.attempt_id,
                manifest.manifest_revision,
                manifest.candidate_digest,
                manifest.input_digest,
                manifest.claim_generation,
            )
            if actual != expected:
                raise ActionIdentityMismatchError(ActionIdentityMismatchError.code)
            if attempt.status == AttemptStatus.COMPLETED:
                event_row = connection.execute(
                    """
                    SELECT * FROM campaign_events
                    WHERE workspace_id = ? AND campaign_id = ? AND event_type = ?
                      AND json_extract(payload_json, '$.attempt_id') = ?
                    ORDER BY cursor DESC LIMIT 1
                    """,
                    (
                        manifest.workspace_id,
                        manifest.campaign_id,
                        "campaign:action-completed",
                        manifest.attempt_id,
                    ),
                ).fetchone()
                campaign_row = connection.execute(
                    "SELECT version FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                    (manifest.workspace_id, manifest.campaign_id),
                ).fetchone()
                return RuntimeCompletion(
                    attempt,
                    int(campaign_row["version"]),
                    self._event_from_row(event_row),
                    replayed=True,
                )
            if attempt.status not in {AttemptStatus.RUNNING, AttemptStatus.UNKNOWN}:
                raise ActionClaimConflictError(ActionClaimConflictError.code)
            if not reconcile:
                lease = connection.execute(
                    """
                    SELECT 1 FROM campaign_scheduler_leases
                    WHERE lease_key = ? AND owner_id = ? AND generation = ? AND expires_at > ?
                    """,
                    (
                        f"action:{manifest.action_id}",
                        worker_id,
                        manifest.claim_generation,
                        _iso(completed_at),
                    ),
                ).fetchone()
                if attempt.lease_owner != worker_id or lease is None:
                    raise LeaseLostError(LeaseLostError.code)
            action_row = connection.execute(
                "SELECT * FROM campaign_actions WHERE workspace_id = ? AND action_id = ?",
                (manifest.workspace_id, manifest.action_id),
            ).fetchone()
            reservation = json.loads(action_row["reservation_json"])
            if (dataset_spec is None) != (dataset_version_spec is None):
                raise CampaignPersistenceError("campaign_generated_dataset_contract_incomplete")
            if dataset_spec is not None and dataset_version_spec is not None:
                self._register_generated_dataset_in_transaction(
                    connection,
                    attempt,
                    dataset_spec,
                    dataset_version_spec,
                )
            for output in manifest.outputs:
                artifact_id = f"artifact-{hashlib.sha256(f'{manifest.attempt_id}:{output.path}'.encode()).hexdigest()[:24]}"
                metadata: dict[str, Any] = {"attempt_id": manifest.attempt_id}
                metadata.update(dict((artifact_metadata_by_path or {}).get(output.path, {})))
                if output.schema_name == "huggingface_model_file.v1" and output.path.startswith(
                    "final/"
                ):
                    metadata["relative_path"] = output.path.removeprefix("final/")
                if output.schema_name == "huggingface_checkpoint_file.v1":
                    parts = PurePosixPath(output.path).parts
                    if (
                        len(parts) < 3
                        or parts[0] != "checkpoints"
                        or not parts[1].startswith("step-")
                        or not parts[1].removeprefix("step-").isdigit()
                    ):
                        raise CampaignPersistenceError(
                            "campaign_training_checkpoint_artifact_invalid"
                        )
                    metadata["checkpoint_step"] = int(parts[1].removeprefix("step-"))
                    metadata["relative_path"] = PurePosixPath(*parts[2:]).as_posix()
                if (
                    output.schema_name == NEMO_GYM_CAMPAIGN_EVIDENCE_SCHEMA
                    and not _sealed_reference(sealed_directory).startswith("bashgym-remote-seal://")
                ):
                    evidence = load_nemo_gym_campaign_evidence(
                        Path(sealed_directory) / output.path,
                        expected_attempt=attempt,
                    )
                    metadata["nemo_gym"] = evidence.bounded_reference(
                        artifact_id=artifact_id,
                        artifact_sha256=output.sha256,
                    )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO campaign_artifacts(
                        workspace_id, campaign_id, artifact_id, producer_action_id,
                        uri, sha256, size_bytes, schema_name, sealed, valid,
                        metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
                    """,
                    (
                        manifest.workspace_id,
                        manifest.campaign_id,
                        artifact_id,
                        manifest.action_id,
                        _artifact_reference(sealed_directory, output.path),
                        output.sha256,
                        output.size_bytes,
                        output.schema_name,
                        _json(metadata),
                        _iso(completed_at),
                    ),
                )
            settlement = BudgetLedgerEntry(
                entry_id=(
                    f"budget-settle-{manifest.action_id}"
                    if attempt.attempt_number == 1
                    else f"budget-settle-{manifest.action_id}-attempt-{attempt.attempt_number}"
                ),
                workspace_id=manifest.workspace_id,
                campaign_id=manifest.campaign_id,
                unit=reservation["unit"],
                kind=BudgetEntryKind.SETTLE,
                reserved_delta=-float(reservation["amount"]),
                actual_delta=_settlement_actual_cost(
                    unit=reservation["unit"],
                    reservation_amount=float(reservation["amount"]),
                    manifest=manifest,
                ),
                action_id=manifest.action_id,
                evidence={
                    "seal_uri": str(sealed_directory),
                    "resource_usage": [
                        item.model_dump(mode="json") for item in manifest.resource_usage
                    ],
                },
                actor_id="campaign-controller",
                created_at=completed_at,
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO campaign_budget_ledger(
                    workspace_id, campaign_id, entry_id, unit, entry_kind,
                    reserved_delta, actual_delta, limit_delta, action_id,
                    evidence_json, actor_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?)
                """,
                (
                    settlement.workspace_id,
                    settlement.campaign_id,
                    settlement.entry_id,
                    settlement.unit,
                    settlement.kind.value,
                    settlement.reserved_delta,
                    settlement.actual_delta,
                    settlement.action_id,
                    _json(settlement.evidence),
                    settlement.actor_id,
                    _iso(completed_at),
                ),
            )
            connection.execute(
                """
                UPDATE campaign_attempts SET status = ?, result_json = ?, updated_at = ?
                WHERE workspace_id = ? AND attempt_id = ? AND claim_generation = ?
                """,
                (
                    AttemptStatus.COMPLETED.value,
                    _json(manifest.model_dump(mode="json")),
                    _iso(completed_at),
                    manifest.workspace_id,
                    manifest.attempt_id,
                    manifest.claim_generation,
                ),
            )
            connection.execute(
                """
                UPDATE campaign_actions SET status = ?, sealed_result_uri = ?,
                    version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND action_id = ?
                """,
                (
                    ActionStatus.COMPLETED.value,
                    str(sealed_directory),
                    _iso(completed_at),
                    manifest.workspace_id,
                    manifest.action_id,
                ),
            )
            study_row = connection.execute(
                "SELECT * FROM campaign_studies WHERE workspace_id = ? AND study_id = ?",
                (manifest.workspace_id, manifest.study_id),
            ).fetchone()
            plan = StagePlan.model_validate_json(study_row["stage_plan_json"])
            next_index = int(study_row["current_stage_index"]) + 1
            finished = next_index >= len(plan.items)
            next_status = (
                StudyStatus.COMPLETED
                if finished
                else _study_status_for_stage(plan.items[next_index].stage)
            )
            connection.execute(
                """
                UPDATE campaign_studies SET status = ?, current_stage_index = ?,
                    version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND study_id = ?
                """,
                (
                    next_status.value,
                    next_index,
                    _iso(completed_at),
                    manifest.workspace_id,
                    manifest.study_id,
                ),
            )
            campaign_row = connection.execute(
                "SELECT * FROM campaigns WHERE workspace_id = ? AND campaign_id = ?",
                (manifest.workspace_id, manifest.campaign_id),
            ).fetchone()
            campaign = self._campaign_from_row(campaign_row)
            connection.execute(
                """
                UPDATE campaigns SET active_action_id = NULL, active_study_id = ?,
                    version = version + 1, updated_at = ?
                WHERE workspace_id = ? AND campaign_id = ? AND version = ?
                """,
                (
                    None if finished else manifest.study_id,
                    _iso(completed_at),
                    manifest.workspace_id,
                    manifest.campaign_id,
                    campaign.version,
                ),
            )
            lease_key = f"action:{manifest.action_id}"
            connection.execute(
                """
                UPDATE campaign_scheduler_leases SET expires_at = ?, heartbeat_at = ?
                WHERE lease_key = ? AND generation = ?
                """,
                (_iso(completed_at), _iso(completed_at), lease_key, manifest.claim_generation),
            )
            event = CampaignEvent(
                event_id=f"evt-{hashlib.sha256(f'complete:{manifest.attempt_id}'.encode()).hexdigest()[:24]}",
                workspace_id=manifest.workspace_id,
                campaign_id=manifest.campaign_id,
                sequence=self._next_event_sequence(
                    connection, manifest.workspace_id, manifest.campaign_id
                ),
                aggregate_version=campaign.version + 1,
                event_type="campaign:action-completed",
                payload={
                    "action_id": manifest.action_id,
                    "attempt_id": manifest.attempt_id,
                    "study_id": manifest.study_id,
                    "stage": attempt.stage.value,
                    "sealed_result_uri": str(sealed_directory),
                    "reused_from_attempt_id": reused_from_attempt_id(manifest),
                },
                actor_id="campaign-controller",
                credential_kind=CredentialKind.CONTROLLER,
                correlation_id=f"worker-{worker_id}",
                idempotency_key=f"complete-{manifest.attempt_id}",
                created_at=completed_at,
            )
            self._insert_event(connection, event)
            completed = connection.execute(
                self._attempt_select() + " WHERE t.workspace_id = ? AND t.attempt_id = ?",
                (manifest.workspace_id, manifest.attempt_id),
            ).fetchone()
        return RuntimeCompletion(
            self._attempt_from_row(completed),
            campaign.version + 1,
            event,
        )


__all__ = [
    "ActionClaimConflictError",
    "ActionIdentityMismatchError",
    "ActionSpec",
    "CampaignRuntimeRepository",
    "CampaignArtifactRecord",
    "ReusableCompletion",
    "RuntimeCompletion",
    "RemoteRunRecord",
]
