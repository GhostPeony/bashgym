"""Historical receipts retain their exact authenticated payload and replay identity."""

import hashlib
import hmac
import json

import pytest

from bashgym.campaigns.artifacts import SEAL_FILENAME, ArtifactSealer, ArtifactSealError
from bashgym.campaigns.autoresearch import (
    AutoResearchConflictError,
    AutoResearchResult,
    ExperimentOutcome,
    ExperimentRole,
)
from bashgym.campaigns.contracts import FailureClass, canonical_hash
from bashgym.campaigns.executors import FakeExecutor
from bashgym.campaigns.method_policy import AutoResearchMethodThresholds
from tests.campaigns.test_artifacts import request
from tests.campaigns.test_autoresearch_campaign import (
    activate,
    fresh_core,
    result,
    select_and_finish,
)
from tests.campaigns.test_proposals import principal, proposal

KEY = b"historical-fixture-key-only-000000"
KEY_VERSION = "historical-test-v1"


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def legacy_seal(tmp_path):
    sealer = ArtifactSealer(KEY, key_version=KEY_VERSION)
    directory, manifest = FakeExecutor(tmp_path / "artifacts", sealer).execute(request())
    raw = manifest.model_dump(mode="json")
    assert raw.pop("failure_class") is None
    envelope = {
        "schema_version": "sealed_action_result_envelope.v1",
        "key_version": KEY_VERSION,
        "manifest": raw,
        "signature": hmac.new(KEY, canonical_bytes(raw), hashlib.sha256).hexdigest(),
    }
    payload = canonical_bytes(envelope)
    (directory / SEAL_FILENAME).write_bytes(payload)
    return sealer, directory, manifest, payload


def test_legacy_local_seal_verifies_without_rewriting_original_bytes(tmp_path):
    sealer, directory, manifest, payload = legacy_seal(tmp_path)

    assert sealer.verify(directory, expected_claim_generation=3) == manifest
    assert (directory / SEAL_FILENAME).read_bytes() == payload
    with pytest.raises(ArtifactSealError, match="claim generation mismatch"):
        sealer.verify(directory, expected_claim_generation=4)
    (directory / "summary.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ArtifactSealError, match="hash mismatch"):
        sealer.verify(directory)


def test_legacy_envelope_authenticates_original_fields_before_typed_defaults(tmp_path):
    sealer, _directory, manifest, payload = legacy_seal(tmp_path)

    assert sealer.verify_envelope_bytes(payload, expected_attempt_id="attempt-1") == manifest
    tampered = json.loads(payload)
    tampered["manifest"]["claim_generation"] += 1
    with pytest.raises(ArtifactSealError, match="invalid seal envelope"):
        sealer.verify_envelope_bytes(canonical_bytes(tampered))


def test_legacy_remote_reference_requires_the_exact_original_envelope_digest(tmp_path):
    sealer, _directory, manifest, payload = legacy_seal(tmp_path)
    reference = (
        f"bashgym-remote-seal://{manifest.compute_profile_id}/{manifest.attempt_id}/sha256/"
        f"{hashlib.sha256(payload).hexdigest()}"
    )

    recovered = sealer.envelope_bytes_for_reference(manifest, reference)
    assert recovered == payload
    assert sealer.verify_envelope_bytes(recovered) == manifest
    with pytest.raises(ArtifactSealError):
        sealer.envelope_bytes_for_reference(
            manifest, reference[:-1] + ("1" if reference[-1] == "0" else "0")
        )
    changed = manifest.model_copy(
        update={"outcome": "failed", "failure_class": FailureClass.INFRASTRUCTURE}
    )
    with pytest.raises(ArtifactSealError):
        sealer.envelope_bytes_for_reference(changed, reference)


def legacy_spec(repository):
    with repository._connection(immediate=True) as connection:
        row = connection.execute("SELECT spec_json FROM autoresearch_campaign_specs").fetchone()
        raw = json.loads(row["spec_json"])
        raw.pop("method_thresholds")
        payload = json.dumps(raw, sort_keys=True)
        digest = canonical_hash({key: value for key, value in raw.items() if key != "created_at"})
        connection.execute(
            "UPDATE autoresearch_campaign_specs SET spec_json = ?, spec_digest = ?",
            (payload, digest),
        )
    return payload, digest


def stored_spec(repository):
    with repository._connection() as connection:
        return tuple(
            connection.execute(
                "SELECT spec_json, spec_digest FROM autoresearch_campaign_specs"
            ).fetchone()
        )


def test_legacy_spec_replays_without_rewriting_its_payload_or_digest(tmp_path):
    _path, repository, _core = fresh_core(tmp_path)
    original = legacy_spec(repository)
    parsed = repository.get_autoresearch_spec("workspace-a", "campaign-1")

    assert repository.create_autoresearch_spec(parsed) == parsed
    assert stored_spec(repository) == original


@pytest.mark.parametrize("change", ["stored_digest", "nondefault_threshold"])
def test_legacy_spec_compatibility_rejects_corruption_and_changed_policy(tmp_path, change):
    _path, repository, _core = fresh_core(tmp_path)
    legacy_spec(repository)
    parsed = repository.get_autoresearch_spec("workspace-a", "campaign-1")
    if change == "stored_digest":
        with repository._connection(immediate=True) as connection:
            connection.execute(
                "UPDATE autoresearch_campaign_specs SET spec_digest = ?", ("0" * 64,)
            )
    else:
        parsed = parsed.model_copy(
            update={"method_thresholds": AutoResearchMethodThresholds(min_rollout_groups=7)}
        )
    original = stored_spec(repository)

    with pytest.raises(AutoResearchConflictError):
        repository.create_autoresearch_spec(parsed)
    assert stored_spec(repository) == original


def test_legacy_result_replays_without_rewriting_result_or_decision_digest(tmp_path):
    _path, repository, core = fresh_core(tmp_path)
    activate(core)
    core.submit_baseline(
        proposal("baseline-historical", estimated_cost=0.5),
        expected_version=repository.get_campaign("workspace-a", "campaign-1").version,
        principal=principal(repository),
        correlation_id="baseline-historical-submit",
        idempotency_key="baseline-historical-submit",
    )
    study_id, attempt_id = select_and_finish(repository, "baseline-historical", failed=True)
    outcome = result(
        "baseline-historical", study_id, attempt_id, 0.5, role=ExperimentRole.BASELINE
    ).model_copy(update={"outcome": ExperimentOutcome.CRASHED, "metric_value": None, "metrics": {}})
    core.record_result(outcome)
    with repository._connection(immediate=True) as connection:
        row = connection.execute(
            "SELECT result_json, decision_json FROM autoresearch_results"
        ).fetchone()
        raw = json.loads(row["result_json"])
        assert raw.pop("failure_class") is None
        assert raw.pop("metrics") == {}
        legacy_digest = canonical_hash(
            {key: value for key, value in raw.items() if key != "recorded_at"}
        )
        decision = json.loads(row["decision_json"])
        decision["result_digest"] = legacy_digest
        original = (
            json.dumps(raw, sort_keys=True),
            legacy_digest,
            json.dumps(decision, sort_keys=True),
        )
        connection.execute(
            "UPDATE autoresearch_results SET result_json = ?, result_digest = ?, decision_json = ?",
            original,
        )

    replayed = core.record_result(AutoResearchResult.model_validate(raw))
    assert replayed.replayed is True
    assert replayed.decision.result_digest == legacy_digest
    with repository._connection() as connection:
        assert (
            tuple(
                connection.execute(
                    "SELECT result_json, result_digest, decision_json FROM autoresearch_results"
                ).fetchone()
            )
            == original
        )
    assert not outcome.model_copy(update={"metrics": {"other": 1.0}}).digest_matches(legacy_digest)
    assert not outcome.model_copy(
        update={"failure_class": FailureClass.INFRASTRUCTURE}
    ).digest_matches(legacy_digest)
