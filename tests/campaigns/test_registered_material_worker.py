"""A persisted remote attempt must launch the exact captured approval after drift."""

import pytest

from bashgym.campaigns.artifacts import ArtifactSealer
from bashgym.campaigns.registered_materials import capture_registered_script
from bashgym.campaigns.remote import RemoteTrainingAdapter
from bashgym.campaigns.runtime import CampaignRuntimeRepository
from bashgym.campaigns.worker import CampaignWorker
from bashgym.campaigns.worker_service import (
    WorkerRunConfig,
    load_approved_remote_profiles,
    read_worker_config,
    write_worker_config,
)
from tests.campaigns.test_worker import (
    active_repository,
    schedule_remote,
    seed_validated_study,
)


@pytest.mark.parametrize("source_removed", [False, True])
@pytest.mark.parametrize("different_environment", [False, True])
def test_remote_request_uses_captured_bytes_for_a_persisted_attempt_after_source_drift(
    tmp_path, monkeypatch, source_removed, different_environment
):
    state_root = tmp_path / "state"
    monkeypatch.setenv("BASHGYM_DIR", str(state_root))
    database = tmp_path / "campaigns.sqlite3"
    repository = active_repository(database)
    plan = seed_validated_study(repository)
    sealer = ArtifactSealer(b"w" * 32, key_version="worker-test-v1")
    worker = CampaignWorker(
        repository,
        tmp_path / "artifacts",
        sealer,
        data_directory=state_root,
        worker_id="worker-before-drift",
    )
    attempt = schedule_remote(repository, worker, plan, tmp_path)
    profile = next(iter(worker.remote_executor_profiles.values()))
    stage = profile.stages[0]
    approved_bytes = stage.script_path.read_bytes()
    original_attempt = repository.get_attempt("workspace-a", attempt.attempt_id)
    original_executor = dict(original_attempt.executor)
    config_path = state_root / "campaigns" / "worker-config.v1.json"
    config = WorkerRunConfig.for_data_directory(state_root, approved_remote_profiles=(profile,))
    write_worker_config(config_path, config)
    registered_bytes = config_path.read_bytes()
    historical_source = tmp_path / "reviewed-history.py"
    historical_source.write_bytes(approved_bytes)
    changed_source = b"print('unapproved checkout version')\n"
    stage.script_path.write_bytes(changed_source)
    if source_removed:
        stage.script_path.unlink()
    if different_environment:
        monkeypatch.setenv("BASHGYM_DIR", str(tmp_path / "other-state"))
    capture_registered_script(config_path, profile.profile_id, stage.stage, historical_source)

    reloaded_config = read_worker_config(config_path)
    reopened = CampaignRuntimeRepository(database)
    reopened.initialize()
    restarted_worker = CampaignWorker(
        reopened,
        tmp_path / "artifacts",
        sealer,
        data_directory=state_root,
        worker_id="worker-after-drift",
        remote_executor_profiles=load_approved_remote_profiles(reloaded_config),
    )
    persisted_attempt = reopened.get_attempt("workspace-a", attempt.attempt_id)
    request = restarted_worker._remote_request(persisted_attempt)

    assert request.script_path != stage.script_path
    assert request.script_path.is_relative_to(state_root / "campaigns" / "registered-materials")
    assert request.script_path.name == stage.script_path.name
    assert request.script_path.read_bytes() == approved_bytes
    assert RemoteTrainingAdapter._launch_files(request)[0].read_bytes() == approved_bytes
    assert request.input_files == stage.input_files
    assert request.recipe_digest == original_executor["recipe_digest"]
    if source_removed:
        assert not stage.script_path.exists()
    else:
        assert stage.script_path.read_bytes() == changed_source
    assert config_path.read_bytes() == registered_bytes
    assert reloaded_config.approved_remote_profiles[0].model_dump() == profile.model_dump()
    assert reopened.get_attempt("workspace-a", attempt.attempt_id) == original_attempt
    assert persisted_attempt.executor == original_executor
    assert persisted_attempt.executor["script_path"] == str(stage.script_path)
    assert persisted_attempt.executor["expected_script_sha256"] == stage.script_sha256
