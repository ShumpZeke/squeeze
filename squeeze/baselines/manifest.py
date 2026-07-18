from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import uuid
from typing import Any


REQUIRED_VARIANT_IDS = {
    "fp32-reference",
    "uniform-int4",
    "uniform-int8",
    "mixed-edge8-interior4",
}
REQUIRED_METRICS = {
    "kl_divergence",
    "peak_ram_bytes",
    "perplexity",
    "tok_per_s",
}
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def content_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def write_content_addressed_json(
    directory: Path,
    prefix: str,
    payload: Any,
) -> Path:
    encoded = canonical_json_bytes(payload)
    digest = hashlib.sha256(encoded).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{prefix}-{digest}.json"
    if destination.exists():
        if destination.read_bytes() != encoded:
            raise RuntimeError(f"Content-addressed JSON is corrupt: {destination}")
        return destination

    temporary = directory / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _require_sha256(value: object, label: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")


def validate_baseline_report(report: dict[str, Any]) -> None:
    if report.get("schema_version") != 1:
        raise ValueError("Baseline report schema version is invalid")

    provenance = report.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Baseline report provenance is missing")
    required_provenance = {
        "config_snapshot",
        "git_commit",
        "lockfile_sha256",
        "probe_sha256",
        "seed",
    }
    if not required_provenance.issubset(provenance):
        raise ValueError("Baseline provenance quintuple is incomplete")
    _require_sha256(provenance["lockfile_sha256"], "Lockfile fingerprint")
    _require_sha256(provenance["probe_sha256"], "Probe fingerprint")
    if not isinstance(provenance["config_snapshot"], dict):
        raise ValueError("Baseline config snapshot must be a mapping")
    if not isinstance(provenance["seed"], int):
        raise ValueError("Baseline seed must be an integer")

    results = report.get("results")
    if not isinstance(results, list) or len(results) != len(REQUIRED_VARIANT_IDS):
        raise ValueError("Baseline report must contain exactly four permanent results")
    variant_ids = [result.get("variant_id") for result in results if isinstance(result, dict)]
    if len(variant_ids) != len(set(variant_ids)):
        raise ValueError("Baseline report contains a duplicate variant")
    if set(variant_ids) != REQUIRED_VARIANT_IDS:
        raise ValueError("Baseline report variant set is incomplete")

    for result in results:
        capability = result.get("capability_audit")
        if not isinstance(capability, dict) or capability.get("accepted") is not True:
            raise ValueError(f"Baseline capability audit failed: {result.get('variant_id')}")

        artifact = result.get("artifact")
        files = artifact.get("files") if isinstance(artifact, dict) else None
        if not isinstance(files, list) or not files:
            raise ValueError(f"Baseline artifact is empty: {result.get('variant_id')}")
        file_total = 0
        for entry in files:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                raise ValueError("Baseline artifact file entry is invalid")
            byte_count = entry.get("bytes")
            if not isinstance(byte_count, int) or byte_count <= 0:
                raise ValueError("Baseline artifact file is empty")
            _require_sha256(entry.get("sha256"), "Artifact fingerprint")
            file_total += byte_count
        if artifact.get("total_bytes") != file_total:
            raise ValueError("Baseline artifact byte total does not match its files")

        metrics = result.get("metrics")
        if not isinstance(metrics, dict) or not REQUIRED_METRICS.issubset(metrics):
            raise ValueError("Baseline metrics are incomplete")
        for name in REQUIRED_METRICS:
            value = metrics[name]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"Baseline metric must be finite: {name}")
        if metrics["perplexity"] <= 0 or metrics["tok_per_s"] <= 0:
            raise ValueError("Perplexity and throughput must be positive")
        if metrics["kl_divergence"] < 0 or metrics["peak_ram_bytes"] <= 0:
            raise ValueError("KL and peak RAM are outside their valid domains")
