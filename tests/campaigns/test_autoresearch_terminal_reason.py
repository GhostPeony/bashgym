"""Cancelled campaign projections must preserve human closeout reasons."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bashgym.api.campaign_routes import campaign_auth_router, campaign_router
from bashgym.campaigns.auth import CampaignAuthService
from bashgym.campaigns.autoresearch import AutoResearchCampaignCore, AutoResearchNextAction
from bashgym.campaigns.contracts import (
    AutonomyProfile,
    CampaignStatus,
    CampaignTrigger,
    CredentialKind,
)
from bashgym.campaigns.service import CampaignService
from tests.campaigns.test_autoresearch_campaign import activate, fresh_core
from tests.campaigns.test_proposals import principal


@pytest.mark.parametrize(
    ("stop_reason", "expected_code"),
    [
        ("Operator cancelled an obsolete experiment before a result.", "campaign_cancelled"),
        ("operator_closeout", "operator_closeout"),
        (None, "campaign_cancelled"),
    ],
)
def test_cancelled_no_result_state_preserves_reason_and_uses_valid_code(
    tmp_path, monkeypatch, stop_reason, expected_code
):
    monkeypatch.setenv("BASHGYM_DIR", str(tmp_path / "state"))
    _, repository, core = fresh_core(tmp_path, target=None)
    active = activate(core)
    cancelled = (
        CampaignService(repository)
        .transition(
            "workspace-a",
            "campaign-1",
            CampaignTrigger.CANCEL,
            expected_version=active.version,
            principal=principal(repository),
            correlation_id="cancel-obsolete-experiment",
            idempotency_key="cancel-obsolete-experiment",
            stop_reason=stop_reason,
        )
        .campaign
    )
    cancelled = repository.transition_campaign(
        "workspace-a",
        "campaign-1",
        CampaignTrigger.CANCELLATION_SETTLED,
        expected_version=cancelled.version,
        actor_id="fixture-controller",
        credential_kind=CredentialKind.CONTROLLER,
        correlation_id="settle-cancellation",
        idempotency_key="settle-cancellation",
    ).campaign
    events = repository.list_events("workspace-a", "campaign-1")

    state = AutoResearchCampaignCore(repository).state("workspace-a", "campaign-1")

    assert state.campaign_status == CampaignStatus.CANCELLED
    assert state.next_action == AutoResearchNextAction.STOP
    assert state.reason_code == expected_code
    assert state.baseline_verified is False
    assert state.latest_decision is None
    assert state.ready_for_next_proposal is False
    assert repository.list_autoresearch_outcomes("workspace-a", "campaign-1") == ()
    assert repository.get_campaign("workspace-a", "campaign-1") == cancelled
    assert cancelled.stop_reason == stop_reason
    assert repository.list_events("workspace-a", "campaign-1") == events

    auth = CampaignAuthService(repository)
    refresh = auth.issue_refresh_credential(
        actor_id="fixture-reader",
        autonomy_profile=AutonomyProfile.CODEX_TRUSTED,
        workspace_ids=("workspace-a",),
    )
    access = auth.exchange_refresh(refresh.raw_token).raw_token
    app = FastAPI()
    app.state.campaign_repository = repository
    app.state.campaign_auth_service = auth
    app.state.campaign_templates = {}
    app.state.campaign_worker_config_path = tmp_path / "missing-worker-config.json"
    app.include_router(campaign_auth_router)
    app.include_router(campaign_router)
    with TestClient(app) as client:
        query = {"workspace_id": "workspace-a"}
        headers = {"Authorization": f"Bearer {access}"}
        ledger = client.get("/api/campaigns/campaign-1/ledger", params=query, headers=headers)
        research = client.get(
            "/api/campaigns/campaign-1/research-state", params=query, headers=headers
        )
    assert ledger.status_code == 200, ledger.text
    assert ledger.json()["autoresearch"]["state"]["reason_code"] == expected_code
    assert ledger.json()["autoresearch"]["outcomes"] == []
    assert research.status_code == 200, research.text
    report = research.json()
    assert report["runtime"]["campaign_status"] == "cancelled"
    assert report["next_action"] == "stop"
    assert report["reason_code"] == expected_code
    assert report["iteration"] == 0
    assert report["metric_comparison"] == {"best_metric": None, "latest_decision": None}
    assert report["report"] is None
    assert report["markdown"]
    assert repository.get_campaign("workspace-a", "campaign-1").stop_reason == stop_reason
