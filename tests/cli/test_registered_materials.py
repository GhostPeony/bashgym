"""The operator capture command must preserve the existing approval verbatim."""

import json

from bashgym.campaigns.worker_service import (
    WorkerRunConfig,
    read_worker_config,
    write_worker_config,
)
from bashgym.cli import main
from tests.campaigns.test_worker_service import approved_profile


def test_capture_script_cli_recovers_approved_bytes_without_rewriting_registration(
    tmp_path, monkeypatch, capsys
):
    state_root = tmp_path / "state"
    monkeypatch.setenv("BASHGYM_DIR", str(state_root))
    profile = approved_profile(tmp_path)
    stage = profile.stages[0]
    approved_bytes = stage.script_path.read_bytes()
    historical_source = tmp_path / "reviewed-history.py"
    historical_source.write_bytes(approved_bytes)
    config_path = state_root / "campaigns" / "worker-config.v1.json"
    config = WorkerRunConfig.for_data_directory(state_root, approved_remote_profiles=(profile,))
    write_worker_config(config_path, config)
    registered_bytes = config_path.read_bytes()
    original_profile = profile.model_dump(mode="json")
    changed_source = b"print('new checkout version')\n"
    stage.script_path.write_bytes(changed_source)
    args = [
        "campaign",
        "capture-script",
        "--profile-id",
        profile.profile_id,
        "--stage",
        stage.stage.value,
        "--source",
        str(historical_source),
        "--json",
    ]

    for _ in range(2):
        assert main(args) == 0
        receipt = json.loads(capsys.readouterr().out)
        assert receipt == {
            "ok": True,
            "schema_version": "campaign_registered_script_capture.v1",
            "profile_id": profile.profile_id,
            "stage": stage.stage.value,
            "sha256": stage.script_sha256,
            "size_bytes": len(approved_bytes),
        }
        assert config_path.read_bytes() == registered_bytes
        reloaded = read_worker_config(config_path)
        assert reloaded.model_dump(mode="json") == config.model_dump(mode="json")
        assert reloaded.approved_remote_profiles[0].model_dump(mode="json") == original_profile
        assert stage.script_path.read_bytes() == changed_source

    captures = list((state_root / "campaigns" / "registered-materials").rglob("*.py"))
    assert len(captures) == 1
    assert captures[0].name == stage.script_path.name
    assert captures[0].read_bytes() == approved_bytes
