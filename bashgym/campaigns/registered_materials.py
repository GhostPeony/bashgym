"""Recover exact approved launcher bytes without changing campaign identities."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from bashgym.campaigns.contracts import StageKind
from bashgym.config import get_bashgym_dir


def _captured_path(registered_path: Path, sha256: str, data_directory: Path | None = None) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("approved script digest is invalid")
    root = (data_directory or get_bashgym_dir()).expanduser().resolve()
    candidate = root / "campaigns" / "registered-materials" / sha256 / registered_path.name
    for component in (candidate, *candidate.parents):
        if component == root:
            break
        if component.is_symlink():
            raise ValueError("approved script material must not use symlinks")
    return candidate


def _verified_bytes(path: Path, sha256: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("approved compute script must be a regular non-symlink file")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha256:
        raise ValueError("approved training script hash mismatch")
    return payload


def resolve_script(
    registered_path: Path, sha256: str, *, data_directory: Path | None = None
) -> Path:
    """Resolve only approved bytes; a corrupt capture never falls back silently."""
    captured = _captured_path(registered_path, sha256, data_directory)
    selected = captured if captured.exists() else registered_path
    _verified_bytes(selected, sha256)
    return selected


def capture_registered_script(
    config_path: Path, profile_id: str, stage: StageKind, source: Path
) -> dict[str, str | int]:
    """Atomically capture bytes matching one existing installation approval.

    Read raw configuration so recovery remains possible when another registered
    file has drifted. The expected digest comes from that registration, never the
    proposed replacement. No profile, path, digest or historical attempt changes.
    """
    config = json.loads(config_path.read_text(encoding="utf-8"))
    matches = [
        item
        for profile in config.get("approved_remote_profiles", ())
        if profile.get("profile_id") == profile_id
        for item in profile.get("stages", ())
        if item.get("stage") == stage.value
    ]
    if len(matches) != 1:
        raise ValueError("approved script registration must resolve exactly once")
    registration = matches[0]
    registered = Path(registration["script_path"])
    digest = registration["script_sha256"]
    if registered.suffix.casefold() != ".py":
        raise ValueError("approved compute script must be a Python file")
    payload = _verified_bytes(source, digest)
    destination = _captured_path(registered, digest, Path(config["data_directory"]))
    if destination.exists():
        _verified_bytes(destination, digest)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".capture-{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                _verified_bytes(destination, digest)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "schema_version": "campaign_registered_script_capture.v1",
        "profile_id": profile_id,
        "stage": stage.value,
        "sha256": digest,
        "size_bytes": len(payload),
    }
