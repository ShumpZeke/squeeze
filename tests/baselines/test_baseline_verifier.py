"""Independent evidence checks unique to the M4 baseline artifacts."""

import hashlib
from pathlib import Path

import pytest

from squeeze.baselines.manifest import canonical_json_bytes, content_sha256
from squeeze.verify.baselines import verify_artifact_files, verify_snapshot_link


def test_artifact_verifier_rehashes_bytes_and_rejects_corruption(tmp_path) -> None:
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"real bytes")
    receipt = {
        "files": [
            {
                "path": "artifact.bin",
                "bytes": artifact.stat().st_size,
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        ],
        "total_bytes": artifact.stat().st_size,
    }

    verify_artifact_files(receipt, project_root=tmp_path)

    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes|fingerprint"):
        verify_artifact_files(receipt, project_root=tmp_path)


def test_snapshot_link_must_match_hash_and_canonical_report(tmp_path) -> None:
    payload = {
        "schema_version": 1,
        "provenance": {"seed": 1729},
        "results": [],
    }
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_bytes(canonical_json_bytes(payload))
    report = {
        **payload,
        "immutable_snapshot": {
            "path": "snapshot.json",
            "sha256": content_sha256(payload),
        },
    }

    verify_snapshot_link(report, project_root=tmp_path)

    report["results"] = [{"variant_id": "changed"}]
    with pytest.raises(ValueError, match="canonical"):
        verify_snapshot_link(report, project_root=tmp_path)


def test_verifier_rejects_paths_outside_project(tmp_path) -> None:
    outside = tmp_path.parent / "outside.bin"
    outside.write_bytes(b"x")
    receipt = {
        "files": [
            {
                "path": "../outside.bin",
                "bytes": 1,
                "sha256": hashlib.sha256(b"x").hexdigest(),
            }
        ],
        "total_bytes": 1,
    }
    try:
        with pytest.raises(ValueError, match="escapes"):
            verify_artifact_files(receipt, project_root=tmp_path)
    finally:
        outside.unlink(missing_ok=True)
