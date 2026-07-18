from __future__ import annotations

import math
import re
from typing import Any


SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
EXPECTED_BLOCKS = {f"gpt_neox.layers.{index}" for index in range(12)}


def _require_sha256(value: object, label: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")


def _validate_artifact(artifact: object) -> None:
    if not isinstance(artifact, dict) or not isinstance(artifact.get("files"), list):
        raise ValueError("M5 candidate artifact receipt is missing")
    files = artifact["files"]
    if not files:
        raise ValueError("M5 candidate artifact is empty")
    total = 0
    for entry in files:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("M5 artifact file entry is invalid")
        byte_count = entry.get("bytes")
        if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count <= 0:
            raise ValueError("M5 artifact file is empty")
        _require_sha256(entry.get("sha256"), "M5 artifact fingerprint")
        total += byte_count
    if artifact.get("total_bytes") != total:
        raise ValueError("M5 artifact byte total does not match its files")


def validate_one_block_report(report: dict[str, Any]) -> None:
    if report.get("schema_version") != 1:
        raise ValueError("M5 report schema version is invalid")
    if report.get("milestone") != "M5-one-block-genome-evaluator":
        raise ValueError("M5 report milestone identity is invalid")

    provenance = report.get("provenance")
    required = {"config_snapshot", "git_commit", "lockfile_sha256", "probe_sha256", "seed"}
    if not isinstance(provenance, dict) or not required.issubset(provenance):
        raise ValueError("M5 provenance quintuple is incomplete")
    if not isinstance(provenance["config_snapshot"], dict):
        raise ValueError("M5 config snapshot must be a mapping")
    if not isinstance(provenance["seed"], int):
        raise ValueError("M5 seed must be an integer")
    _require_sha256(provenance["lockfile_sha256"], "M5 lockfile fingerprint")
    _require_sha256(provenance["probe_sha256"], "M5 probe fingerprint")

    reference = report.get("reference")
    if not isinstance(reference, dict) or not isinstance(reference.get("source_fp16_bytes"), int):
        raise ValueError("M5 actual FP16 size reference is missing")
    if reference["source_fp16_bytes"] <= 0:
        raise ValueError("M5 actual FP16 size reference is empty")

    evaluations = report.get("evaluations")
    if not isinstance(evaluations, list) or len(evaluations) != 12:
        raise ValueError("M5 report requires exactly 12 candidate evaluations")
    protected_blocks = [item.get("protected_block") for item in evaluations if isinstance(item, dict)]
    if len(protected_blocks) != 12 or set(protected_blocks) != EXPECTED_BLOCKS:
        raise ValueError("M5 report must contain one result per transformer block")

    for evaluation in evaluations:
        fingerprint = evaluation.get("schedule_fingerprint")
        _require_sha256(fingerprint, "M5 schedule fingerprint")
        if not isinstance(evaluation.get("schedule"), dict):
            raise ValueError("M5 candidate schedule is missing")
        onnx_schedule = evaluation.get("onnx_schedule")
        if not isinstance(onnx_schedule, dict) or not onnx_schedule:
            raise ValueError("M5 candidate ONNX schedule is empty")
        if set(onnx_schedule.values()) != {"int4", "int8"}:
            raise ValueError("M5 candidate ONNX schedule is not genuinely mixed precision")

        capability = evaluation.get("capability_audit")
        if not isinstance(capability, dict) or capability.get("accepted") is not True:
            raise ValueError("M5 candidate capability audit was not accepted")
        if capability.get("dense_fallback_credit") is not False:
            raise ValueError("M5 candidate received forbidden dense fallback credit")
        if capability.get("scheduled_counts") != {"int4": 44, "int8": 5}:
            raise ValueError("M5 candidate kernel counts do not match the one-block experiment")

        _validate_artifact(evaluation.get("artifact"))
        manifest = evaluation.get("artifact_manifest")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("path"), str):
            raise ValueError("M5 candidate artifact manifest link is missing")
        _require_sha256(manifest.get("sha256"), "M5 candidate manifest fingerprint")

        metrics = evaluation.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("M5 candidate metrics are missing")
        artifact_bytes = metrics.get("artifact_bytes")
        kl = metrics.get("kl_divergence")
        if artifact_bytes != evaluation["artifact"]["total_bytes"]:
            raise ValueError("M5 fitness bytes differ from the actual artifact receipt")
        if not isinstance(kl, (int, float)) or isinstance(kl, bool) or not math.isfinite(kl) or kl < 0:
            raise ValueError("M5 candidate KL is outside its valid domain")
        fitness = evaluation.get("fitness")
        if not isinstance(fitness, (int, float)) or isinstance(fitness, bool) or not math.isfinite(fitness):
            raise ValueError("M5 candidate fitness must be finite")

    expected_champion = max(
        evaluations,
        key=lambda item: (item["fitness"], item["protected_block"]),
    )
    champion = report.get("champion")
    if (
        not isinstance(champion, dict)
        or champion.get("protected_block") != expected_champion["protected_block"]
        or champion.get("schedule_fingerprint") != expected_champion["schedule_fingerprint"]
        or champion.get("fitness") != expected_champion["fitness"]
    ):
        raise ValueError("M5 champion does not have the maximum measured fitness")

    sensitivity = report.get("empirical_sensitivity")
    expected_order = [
        item["protected_block"]
        for item in sorted(
            evaluations,
            key=lambda item: (item["metrics"]["kl_divergence"], item["protected_block"]),
        )
    ]
    if not isinstance(sensitivity, dict) or sensitivity.get("ordered_blocks") != expected_order:
        raise ValueError("M5 empirical sensitivity ranking does not match measured KL")
    if sensitivity.get("best_protected_block") != expected_order[0]:
        raise ValueError("M5 empirical best block does not match measured KL")
    if sensitivity.get("champion_matches_best") is not (
        expected_champion["protected_block"] == expected_order[0]
    ):
        raise ValueError("M5 champion/best sensitivity relationship is inconsistent")
