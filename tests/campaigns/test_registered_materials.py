"""Recovered launcher bytes must match the existing approval exactly."""

import hashlib
import json

import pytest

from bashgym.campaigns.remote import ApprovedRemoteExecutorProfile
from tests.campaigns.test_worker_service import approved_profile


def test_captured_script_survives_checkout_change_without_identity_change(tmp_path, monkeypatch):
    from bashgym.campaigns.registered_materials import capture_registered_script, resolve_script

    monkeypatch.setenv("BASHGYM_DIR", str(tmp_path / "state"))
    profile = approved_profile(tmp_path)
    original = profile.model_dump(mode="json")
    stage = profile.stages[0]
    approved = stage.script_path.read_bytes()
    source = tmp_path / "reviewed-history.py"
    source.write_bytes(approved)
    config = tmp_path / "worker-config.json"
    config.write_text(
        json.dumps(
            {"data_directory": str(tmp_path / "state"), "approved_remote_profiles": [original]}
        )
    )
    stage.script_path.write_text("print('new source')\n")

    receipt = capture_registered_script(config, profile.profile_id, stage.stage, source)
    loaded = ApprovedRemoteExecutorProfile.model_validate(original)
    assert loaded.model_dump(mode="json") == original
    actual = resolve_script(stage.script_path, stage.script_sha256)
    assert actual.read_bytes() == approved
    assert actual.name == stage.script_path.name
    assert receipt["sha256"] == hashlib.sha256(approved).hexdigest()
    assert stage.script_path.read_text() == "print('new source')\n"
    assert capture_registered_script(config, profile.profile_id, stage.stage, source) == receipt


def test_script_capture_rejects_unapproved_bytes(tmp_path, monkeypatch):
    from bashgym.campaigns.registered_materials import capture_registered_script

    monkeypatch.setenv("BASHGYM_DIR", str(tmp_path / "state"))
    profile = approved_profile(tmp_path)
    config = tmp_path / "worker-config.json"
    config.write_text(
        json.dumps(
            {
                "data_directory": str(tmp_path / "state"),
                "approved_remote_profiles": [profile.model_dump(mode="json")],
            }
        )
    )
    bad = tmp_path / "different.py"
    bad.write_text("print('not approved')\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        capture_registered_script(config, profile.profile_id, profile.stages[0].stage, bad)
    assert not (tmp_path / "state" / "campaigns" / "registered-materials").exists()


def test_captured_material_tampering_still_fails_closed(tmp_path, monkeypatch):
    from bashgym.campaigns.registered_materials import capture_registered_script, resolve_script

    monkeypatch.setenv("BASHGYM_DIR", str(tmp_path / "state"))
    profile = approved_profile(tmp_path)
    stage = profile.stages[0]
    config = tmp_path / "worker-config.json"
    config.write_text(
        json.dumps(
            {
                "data_directory": str(tmp_path / "state"),
                "approved_remote_profiles": [profile.model_dump(mode="json")],
            }
        )
    )
    capture_registered_script(config, profile.profile_id, stage.stage, stage.script_path)
    cached = resolve_script(stage.script_path, stage.script_sha256)
    assert cached != stage.script_path
    cached.write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        profile.verify_materials()


def test_missing_capture_does_not_approve_source_drift(tmp_path, monkeypatch):
    monkeypatch.setenv("BASHGYM_DIR", str(tmp_path / "state"))
    profile = approved_profile(tmp_path)
    profile.stages[0].script_path.write_text("unapproved")
    with pytest.raises(ValueError, match="hash mismatch"):
        profile.verify_materials()


def test_material_root_binding_does_not_change_profile_equality(tmp_path):
    profile = approved_profile(tmp_path)
    bound = ApprovedRemoteExecutorProfile.model_validate(
        profile.model_dump(mode="python"), context={"material_root": tmp_path / "state"}
    )

    assert bound.stages[0]._material_root == (tmp_path / "state").resolve()
    assert profile.stages[0]._material_root is None
    assert bound == profile
