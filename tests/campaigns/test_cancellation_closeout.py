"""Cancellation must drain unlaunched work without inventing execution."""

import json
from datetime import timedelta

import pytest

from bashgym.campaigns.contracts import AttemptStatus, CampaignTrigger
from tests.campaigns.test_persistence import transition
from tests.campaigns.test_worker import (
    START,
    active_repository,
    make_worker,
    schedule,
    seed_validated_study,
)


def cancel(repository):
    version = repository.get_campaign("workspace-a", "campaign-1").version
    transition(repository, CampaignTrigger.CANCEL, version, key="cancel-closeout")


def balances(repository):
    with repository._connection() as connection:
        return tuple(
            connection.execute(
                "SELECT COALESCE(SUM(reserved_delta), 0), COALESCE(SUM(actual_delta), 0) "
                "FROM campaign_budget_ledger WHERE campaign_id = 'campaign-1'"
            ).fetchone()
        )


@pytest.mark.parametrize("with_study", [False, True])
def test_cancellation_without_an_attempt_settles_once(tmp_path, with_study):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    if with_study:
        seed_validated_study(repository)
    cancel(repository)

    assert worker.run_once(now=START) == "cancelled"
    campaign = repository.get_campaign("workspace-a", "campaign-1")
    assert campaign.status.value == "cancelled"
    assert campaign.active_action_id is campaign.active_study_id is None
    if with_study:
        with repository._connection() as connection:
            assert (
                connection.execute("SELECT status FROM campaign_studies").fetchone()[0]
                == "cancelled"
            )
    assert worker.run_once(now=START + timedelta(seconds=1)) == "idle"
    events = [event for _, event in repository.list_events("workspace-a", "campaign-1")]
    assert sum(event.event_type == "campaign:cancelled" for event in events) == 1


@pytest.mark.parametrize("executor_kind", ["fake", "ssh_remote", "unavailable_plugin"])
def test_scheduled_cancellation_seals_and_releases_without_execution(
    tmp_path, monkeypatch, executor_kind
):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    plan = seed_validated_study(repository)
    attempt = schedule(repository, worker, plan)
    with repository._connection(immediate=True) as connection:
        connection.execute(
            "UPDATE campaign_attempts SET executor_json = ?", (json.dumps({"kind": executor_kind}),)
        )
    cancel(repository)
    monkeypatch.setattr(
        worker, "_adapter_for", lambda _: pytest.fail("cancelled work reached executor")
    )

    assert worker.run_once(now=START + timedelta(seconds=1)) == "cancelled"
    settled = repository.get_attempt("workspace-a", attempt.attempt_id)
    assert settled.status == AttemptStatus.CANCELLED
    assert settled.claim_generation == 1
    assert settled.sealed_result_uri.startswith("bashgym-controller-state://")
    assert balances(repository) == (0, 0)
    assert worker.run_once(now=START + timedelta(seconds=2)) == "idle"
    assert balances(repository) == (0, 0)
    with repository._connection() as connection:
        receipt = json.loads(
            connection.execute("SELECT result_json FROM campaign_attempts").fetchone()[0]
        )
        assert receipt["outcome"] == "cancelled"
        assert receipt["exit_reason"] == "campaign_cancelled_before_launch"
        assert (
            connection.execute("SELECT status FROM campaign_actions").fetchone()[0] == "cancelled"
        )
        assert (
            connection.execute("SELECT status FROM campaign_studies").fetchone()[0] == "cancelled"
        )
        assert connection.execute("SELECT COUNT(*) FROM campaign_remote_runs").fetchone()[0] == 0
    assert repository.get_campaign("workspace-a", "campaign-1").active_action_id is None


def test_failed_cancellation_seal_rolls_back_claim_and_budget(tmp_path, monkeypatch):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    attempt = schedule(repository, worker, seed_validated_study(repository))
    cancel(repository)
    original = worker._unstarted_cancellation_receipt

    def fail(_):
        raise RuntimeError("seal unavailable")

    monkeypatch.setattr(worker, "_unstarted_cancellation_receipt", fail)
    with pytest.raises(RuntimeError, match="seal unavailable"):
        worker.run_once(now=START + timedelta(seconds=1))
    unchanged = repository.get_attempt("workspace-a", attempt.attempt_id)
    assert unchanged.status == AttemptStatus.SCHEDULED
    assert unchanged.claim_generation == 0
    assert unchanged.lease_owner is None
    assert balances(repository) == (0.25, 0)
    monkeypatch.setattr(worker, "_unstarted_cancellation_receipt", original)
    successor = make_worker(repository, tmp_path, "worker-b")
    assert successor.run_once(now=START + timedelta(seconds=20)) == "cancelled"


def test_completed_seal_survives_cancellation_closeout(tmp_path):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    attempt = schedule(repository, worker, seed_validated_study(repository))
    assert worker.run_once(now=START + timedelta(seconds=1)) == "completed"
    completed = repository.get_attempt("workspace-a", attempt.attempt_id)
    prior_balance = balances(repository)
    cancel(repository)

    assert worker.run_once(now=START + timedelta(seconds=2)) == "cancelled"
    assert repository.get_attempt("workspace-a", attempt.attempt_id) == completed
    assert balances(repository) == prior_balance
    with repository._connection() as connection:
        assert (
            connection.execute("SELECT status FROM campaign_studies").fetchone()[0] == "completed"
        )


def test_cancellation_shortcut_does_not_settle_previously_claimed_work(tmp_path):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    schedule(repository, worker, seed_validated_study(repository))
    claimed = repository.claim_next_action(worker.leader, ttl=timedelta(seconds=15), now=START)
    cancel(repository)

    assert (
        repository.reconcile_cancellation_under_leader(
            worker.leader, worker._unstarted_cancellation_receipt, now=START + timedelta(seconds=1)
        )
        is None
    )
    assert repository.get_attempt("workspace-a", claimed.attempt_id) == claimed
    assert balances(repository) == (0.25, 0)


@pytest.mark.parametrize("proof", ["valid", "missing", "wrong_generation", "live_lease"])
def test_capacity_deferred_cancellation_requires_exact_deferral_proof(tmp_path, monkeypatch, proof):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    schedule(repository, worker, seed_validated_study(repository))
    claimed = repository.claim_next_action(worker.leader, ttl=timedelta(seconds=15), now=START)
    deferred = repository.defer_unlaunched_remote_attempt(
        claimed,
        worker_id=worker.worker_id,
        reasons=("capacity_unavailable",),
        now=START + timedelta(seconds=1),
    )
    assert deferred.claim_generation == 0
    if proof != "valid":
        with repository._connection(immediate=True) as connection:
            if proof == "missing":
                connection.execute(
                    "DELETE FROM campaign_events WHERE event_type = 'campaign:remote-capacity-blocked'"
                )
            elif proof == "wrong_generation":
                connection.execute(
                    "UPDATE campaign_scheduler_leases SET generation = generation + 1 WHERE lease_key LIKE 'action:%'"
                )
            else:
                connection.execute(
                    "UPDATE campaign_scheduler_leases SET expires_at = ? WHERE lease_key LIKE 'action:%'",
                    ((START + timedelta(seconds=30)).isoformat(),),
                )
    cancel(repository)
    monkeypatch.setattr(
        worker,
        "_adapter_for",
        lambda _: pytest.fail("capacity-deferred cancellation reached executor"),
    )
    status = worker.run_once(now=START + timedelta(seconds=2))
    after = repository.get_attempt("workspace-a", claimed.attempt_id)
    if proof == "valid":
        assert status == "cancelled"
        assert after.status == AttemptStatus.CANCELLED
        assert after.claim_generation == claimed.claim_generation + 1
        assert balances(repository) == (0, 0)
    else:
        assert status == "idle"
        assert after == deferred
        assert balances(repository) == (0.25, 0)


@pytest.mark.parametrize("remote_state", ["running", "unknown"])
def test_other_running_campaign_does_not_starve_cancellation(tmp_path, remote_state):
    from bashgym.campaigns.contracts import CredentialKind
    from bashgym.campaigns.remote import RemoteRunState
    from tests.campaigns.test_persistence import campaign, create
    from tests.campaigns.test_worker import FakeRemoteAdapter, schedule_remote

    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    adapter = FakeRemoteAdapter(states=(RemoteRunState(remote_state),))
    worker.remote_adapters["ssh-gpu-lab"] = adapter
    schedule_remote(repository, worker, seed_validated_study(repository), tmp_path)
    assert worker.run_once(now=START) == "remote_" + remote_state
    create(repository, campaign().model_copy(update={"campaign_id": "campaign-2"}))
    for version, trigger in enumerate(
        (
            CampaignTrigger.VALIDATE,
            CampaignTrigger.VALIDATION_PASSED,
            CampaignTrigger.START,
            CampaignTrigger.CANCEL,
        ),
        start=1,
    ):
        repository.transition_campaign(
            "workspace-a",
            "campaign-2",
            trigger,
            expected_version=version,
            actor_id="operator",
            credential_kind=CredentialKind.ACCESS,
            correlation_id="cancel-second",
            idempotency_key=f"second-{version}",
        )

    assert worker.run_once(now=START + timedelta(seconds=1)) == "cancelled"
    assert repository.get_campaign("workspace-a", "campaign-2").status.value == "cancelled"
    assert repository.get_campaign("workspace-a", "campaign-1").status.value == "active"
    assert adapter.launch_count == 1
    assert adapter.terminate_count == 0


def scheduled_retry(repository, worker, *, prior_attempts=1):
    from bashgym.campaigns.contracts import CredentialKind, ResourceUsage

    attempt = schedule(repository, worker, seed_validated_study(repository))
    history = []
    for index in range(prior_attempts):
        claimed = repository.claim_next_action(
            worker.leader, ttl=timedelta(seconds=15), now=START + timedelta(seconds=index * 2)
        )
        manifest = worker.remote_output_sealer.unregistered_executor_manifest(claimed).model_copy(
            update={
                "resource_usage": (
                    ResourceUsage(
                        unit="gpu_hours", amount=0.1, source="fixture", confidence="measured"
                    ),
                )
            }
        )
        worker._settle_controller_state(
            claimed, manifest, now=START + timedelta(seconds=index * 2 + 1)
        )
        history.append(repository.get_attempt("workspace-a", claimed.attempt_id))
        retry = repository.retry_action(
            "workspace-a",
            "campaign-1",
            attempt.action_id,
            expected_version=repository.get_campaign("workspace-a", "campaign-1").version,
            actor_id="operator",
            credential_kind=CredentialKind.ACCESS,
            correlation_id="retry-closeout",
            idempotency_key=f"retry-closeout-{index}",
        )
        attempt = repository.get_attempt("workspace-a", retry.details["attempt_id"])
    return attempt, history


@pytest.mark.parametrize("prior_attempts", [1, 2])
@pytest.mark.parametrize("capacity_deferred", [False, True])
def test_cancel_unlaunched_retry_preserves_prior_seals_and_charges(
    tmp_path, monkeypatch, prior_attempts, capacity_deferred
):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    retry, history = scheduled_retry(repository, worker, prior_attempts=prior_attempts)
    with repository._connection() as connection:
        old_results = [
            tuple(row)
            for row in connection.execute(
                "SELECT attempt_id, result_json FROM campaign_attempts WHERE result_json IS NOT NULL ORDER BY attempt_number"
            )
        ]
        old_ledger = [
            tuple(row)
            for row in connection.execute("SELECT * FROM campaign_budget_ledger ORDER BY entry_id")
        ]
    old_events = repository.list_events("workspace-a", "campaign-1")
    if capacity_deferred:
        claimed = repository.claim_next_action(
            worker.leader, ttl=timedelta(seconds=15), now=START + timedelta(seconds=5)
        )
        repository.defer_unlaunched_remote_attempt(
            claimed,
            worker_id=worker.worker_id,
            reasons=("capacity_unavailable",),
            now=START + timedelta(seconds=6),
        )
    cancel(repository)
    monkeypatch.setattr(
        worker, "_adapter_for", lambda _: pytest.fail("unlaunched retry reached executor")
    )

    assert worker.run_once(now=START + timedelta(seconds=7)) == "cancelled"
    settled = repository.get_attempt("workspace-a", retry.attempt_id)
    assert settled.status == AttemptStatus.CANCELLED
    assert settled.claim_generation > history[-1].claim_generation
    assert balances(repository) == pytest.approx((0, prior_attempts * 0.1))
    assert repository.get_campaign("workspace-a", "campaign-1").status.value == "cancelled"
    assert worker.run_once(now=START + timedelta(seconds=8)) == "idle"
    with repository._connection() as connection:
        assert [
            tuple(row)
            for row in connection.execute(
                "SELECT attempt_id, result_json FROM campaign_attempts WHERE attempt_id != ? ORDER BY attempt_number",
                (retry.attempt_id,),
            )
        ] == old_results
        new_ledger = [
            tuple(row)
            for row in connection.execute("SELECT * FROM campaign_budget_ledger ORDER BY entry_id")
        ]
    assert all(row in new_ledger for row in old_ledger)
    new_events = repository.list_events("workspace-a", "campaign-1")
    assert new_events[: len(old_events)] == old_events
    # The shared action now points to the new receipt; each old attempt's manifest stays intact.
    assert all(
        repository.get_attempt("workspace-a", old.attempt_id).status == AttemptStatus.FAILED
        for old in history
    )


@pytest.mark.parametrize(
    "proof",
    [
        "missing_seal",
        "wrong_identity",
        "missing_settlement",
        "wrong_evidence",
        "unsettled_charge",
        "wrong_charge",
        "missing_artifact",
        "wrong_generation",
        "live_lease",
    ],
)
def test_cancel_unlaunched_retry_requires_settled_matching_history(tmp_path, proof):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    retry, history = scheduled_retry(repository, worker)
    with repository._connection(immediate=True) as connection:
        if proof == "missing_seal":
            connection.execute(
                "UPDATE campaign_attempts SET result_json = NULL WHERE attempt_id = ?",
                (history[0].attempt_id,),
            )
        elif proof == "wrong_identity":
            connection.execute(
                "UPDATE campaign_attempts SET result_json = json_set(result_json, '$.candidate_digest', ?) WHERE attempt_id = ?",
                ("f" * 64, history[0].attempt_id),
            )
        elif proof == "missing_settlement":
            connection.execute("DELETE FROM campaign_budget_ledger WHERE entry_kind = 'settle'")
        elif proof == "wrong_evidence":
            connection.execute(
                "UPDATE campaign_budget_ledger SET evidence_json = json_set(evidence_json, '$.seal_uri', '') WHERE entry_kind = 'settle'"
            )
        elif proof == "unsettled_charge":
            connection.execute(
                "UPDATE campaign_budget_ledger SET reserved_delta = reserved_delta + 0.1 WHERE entry_kind = 'settle'"
            )
        elif proof == "wrong_charge":
            connection.execute(
                "UPDATE campaign_budget_ledger SET actual_delta = 0.17 WHERE entry_kind = 'settle'"
            )
        elif proof == "missing_artifact":
            connection.execute("DELETE FROM campaign_artifacts")
        elif proof == "wrong_generation":
            connection.execute(
                "UPDATE campaign_scheduler_leases SET generation = generation + 1 WHERE lease_key LIKE 'action:%'"
            )
        else:
            connection.execute(
                "UPDATE campaign_scheduler_leases SET expires_at = ? WHERE lease_key LIKE 'action:%'",
                ((START + timedelta(seconds=30)).isoformat(),),
            )
    cancel(repository)
    before = balances(repository)

    assert worker.run_once(now=START + timedelta(seconds=7)) == "idle"
    assert repository.get_attempt("workspace-a", retry.attempt_id).status == AttemptStatus.SCHEDULED
    assert repository.get_campaign("workspace-a", "campaign-1").status.value == "cancelling"
    assert balances(repository) == before


def test_cancel_retry_preserves_historical_full_reservation_charge(tmp_path):
    repository = active_repository(tmp_path / "campaigns.sqlite3")
    worker = make_worker(repository, tmp_path, "worker-a")
    retry, _history = scheduled_retry(repository, worker)
    with repository._connection(immediate=True) as connection:
        connection.execute(
            "UPDATE campaign_budget_ledger SET actual_delta = 0.25 WHERE entry_kind = 'settle'"
        )
        old_settlement = tuple(
            connection.execute(
                "SELECT * FROM campaign_budget_ledger WHERE entry_kind = 'settle'"
            ).fetchone()
        )
    cancel(repository)

    assert worker.run_once(now=START + timedelta(seconds=7)) == "cancelled"
    assert repository.get_attempt("workspace-a", retry.attempt_id).status == AttemptStatus.CANCELLED
    assert balances(repository) == (0, 0.25)
    with repository._connection() as connection:
        assert old_settlement in [
            tuple(row) for row in connection.execute("SELECT * FROM campaign_budget_ledger")
        ]
