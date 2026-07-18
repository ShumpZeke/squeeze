from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from squeeze.search.tier1 import full_fitness


SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def _sha(value: object, label: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a SHA-256 digest")


def _artifact(receipt: object) -> int:
    if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), list) or not receipt["files"]:
        raise ValueError("Tier 1 candidate artifact receipt is empty")
    total = 0
    for entry in receipt["files"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Tier 1 artifact file entry is invalid")
        count = entry.get("bytes")
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ValueError("Tier 1 artifact file bytes are invalid")
        _sha(entry.get("sha256"), "Tier 1 artifact fingerprint")
        total += count
    if receipt.get("total_bytes") != total:
        raise ValueError("Tier 1 artifact total bytes changed")
    return total


def validate_tier1_report(report: dict[str, Any]) -> None:
    if report.get("schema_version") != 1 or report.get("milestone") != "M6-tier1-whole-model-search":
        raise ValueError("Tier 1 report schema or milestone is invalid")
    provenance = report.get("provenance")
    required = {"config_snapshot", "git_commit", "lockfile_sha256", "probe_sha256", "seed"}
    if not isinstance(provenance, dict) or not required.issubset(provenance):
        raise ValueError("Tier 1 provenance quintuple is incomplete")
    config = provenance["config_snapshot"]
    if not isinstance(config, dict) or not isinstance(provenance["seed"], int):
        raise ValueError("Tier 1 config snapshot or seed is invalid")
    _sha(provenance["lockfile_sha256"], "Tier 1 lock fingerprint")
    _sha(provenance["probe_sha256"], "Tier 1 probe fingerprint")
    _sha(report.get("evaluation_identity"), "Tier 1 evaluator identity")
    identity_components = report.get("evaluation_identity_components")
    if not isinstance(identity_components, dict):
        raise ValueError("Tier 1 evaluator identity components are missing")
    expected_identity = hashlib.sha256(
        json.dumps(identity_components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if report["evaluation_identity"].lower() != expected_identity:
        raise ValueError("Tier 1 evaluator identity does not match its components")

    source = report.get("reference", {}).get("source_fp16")
    if not isinstance(source, dict) or not isinstance(source.get("bytes"), int) or source["bytes"] <= 0:
        raise ValueError("Tier 1 actual FP16 source size is missing")
    if not isinstance(report.get("local_llm", {}).get("model"), str):
        raise ValueError("Tier 1 local-LLM identity is missing")
    stage1_reference = report.get("reference", {}).get("stage1_fp32_target_cpu")
    if (
        not isinstance(stage1_reference, dict)
        or not isinstance(stage1_reference.get("tok_per_s"), (int, float))
        or stage1_reference["tok_per_s"] <= 0
    ):
        raise ValueError("Tier 1 FP32 target-CPU speed reference is missing")
    speed_cache = stage1_reference.get("cache")
    if (
        not isinstance(speed_cache, dict)
        or not isinstance(speed_cache.get("path"), str)
        or not isinstance(speed_cache.get("bytes"), int)
        or speed_cache["bytes"] <= 0
        or not isinstance(speed_cache.get("identity"), dict)
    ):
        raise ValueError("Tier 1 Stage 1 reference-speed cache receipt is missing")
    _sha(speed_cache.get("sha256"), "Tier 1 Stage 1 reference-speed cache fingerprint")
    stage2_reference = report.get("reference", {}).get("stage2_fp32")
    baseline_report = stage2_reference.get("baseline_report") if isinstance(stage2_reference, dict) else None
    stage2_reference_metrics = stage2_reference.get("metrics") if isinstance(stage2_reference, dict) else None
    if (
        not isinstance(baseline_report, dict)
        or not isinstance(baseline_report.get("path"), str)
        or not isinstance(baseline_report.get("bytes"), int)
        or baseline_report["bytes"] <= 0
        or not isinstance(stage2_reference_metrics, dict)
    ):
        raise ValueError("Tier 1 committed Stage 2 baseline receipt is missing")
    _sha(baseline_report.get("sha256"), "Tier 1 Stage 2 baseline report fingerprint")
    if identity_components.get("committed_baseline_report") != baseline_report:
        raise ValueError("Tier 1 baseline identity is absent from evaluator identity")
    for name in ("perplexity", "kl_divergence", "tok_per_s", "peak_ram_bytes"):
        value = stage2_reference_metrics.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Tier 1 Stage 2 reference metric is invalid: {name}")
    if (
        stage2_reference_metrics["perplexity"] <= 0
        or stage2_reference_metrics["kl_divergence"] < 0
        or stage2_reference_metrics["tok_per_s"] <= 0
        or stage2_reference_metrics["peak_ram_bytes"] <= 0
    ):
        raise ValueError("Tier 1 Stage 2 reference metrics are outside their valid domains")
    committed_uniform4 = report.get("reference", {}).get("committed_uniform_int4")
    if not isinstance(committed_uniform4, dict):
        raise ValueError("Tier 1 committed uniform INT4 baseline metrics are missing")
    provider_audit = report.get("stage1_provider_audit")
    if (
        not isinstance(provider_audit, dict)
        or provider_audit.get("accepted") is not True
        or provider_audit.get("configured_providers", [None])[0] != "CUDAExecutionProvider"
        or provider_audit.get("scheduled_operator_total") != 49
        or provider_audit.get("cuda_quantized_operator_count", 0) <= 0
    ):
        raise ValueError("Tier 1 Stage 1 CUDA provider audit failed")

    search = report.get("search")
    if not isinstance(search, dict) or search.get("islands", 0) < 2:
        raise ValueError("Tier 1 search did not run at least two islands")
    generation = search.get("generation")
    if not isinstance(generation, int) or generation <= 0:
        raise ValueError("Tier 1 generation count is invalid")
    resume_count = search.get("resume_count")
    if not isinstance(resume_count, int) or isinstance(resume_count, bool) or resume_count < 0:
        raise ValueError("Tier 1 checkpoint resume count is invalid")
    for arm in ("random", "local-llm"):
        stats = search.get("arm_stats", {}).get(arm)
        if not isinstance(stats, dict) or stats.get("proposals", 0) <= 0:
            raise ValueError(f"Tier 1 mutation arm did not run: {arm}")
    proposer_stats = report["local_llm"].get("proposal_stats")
    local_proposals = search["arm_stats"]["local-llm"]["proposals"]
    if (
        not isinstance(proposer_stats, dict)
        or proposer_stats.get("accepted_changes") != local_proposals
        or proposer_stats.get("api_calls", 0) < local_proposals
        or proposer_stats.get("repaired_noops", 0) > proposer_stats.get("noop_responses", -1)
    ):
        raise ValueError("Tier 1 local-LLM proposal/repair accounting is invalid")
    cells = search.get("archive", {}).get("cells")
    if not isinstance(cells, list) or len(cells) < 2:
        raise ValueError("Tier 1 MAP-Elites archive did not retain multiple tradeoffs")
    checkpoint = search.get("checkpoint")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("path"), str):
        raise ValueError("Tier 1 checkpoint receipt is missing")
    if not isinstance(checkpoint.get("bytes"), int) or checkpoint["bytes"] <= 0:
        raise ValueError("Tier 1 checkpoint is empty")
    _sha(checkpoint.get("sha256"), "Tier 1 checkpoint fingerprint")

    interval = int(config["heldout_interval"])
    expected_heldout = list(range(interval, generation + 1, interval))
    heldout = search.get("heldout_checks")
    if not isinstance(heldout, list) or [item.get("generation") for item in heldout] != expected_heldout:
        raise ValueError("Tier 1 heldout checks are missing or out of order")
    if any(item.get("passed") is not True for item in heldout):
        raise ValueError("Tier 1 heldout quality check failed")

    evaluations = report.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("Tier 1 report has no candidate evaluations")
    if search.get("candidate_count") != len(evaluations):
        raise ValueError("Tier 1 candidate count changed")
    fingerprints = [item.get("schedule_fingerprint") for item in evaluations]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Tier 1 report contains duplicate schedule fingerprints")
    for fingerprint in fingerprints:
        _sha(fingerprint, "Tier 1 schedule fingerprint")

    by_fingerprint = {}
    for evaluation in evaluations:
        if not isinstance(evaluation.get("schedule"), dict):
            raise ValueError("Tier 1 candidate schedule is missing")
        actual_bytes = _artifact(evaluation.get("artifact"))
        manifest = evaluation.get("artifact_manifest")
        if not isinstance(manifest, dict) or not isinstance(manifest.get("path"), str):
            raise ValueError("Tier 1 candidate manifest link is missing")
        _sha(manifest.get("sha256"), "Tier 1 candidate manifest fingerprint")
        capability = evaluation.get("capability_audit")
        if not isinstance(capability, dict) or capability.get("accepted") is not True:
            raise ValueError("Tier 1 candidate capability audit failed")
        if capability.get("dense_fallback_credit") is not False:
            raise ValueError("Tier 1 candidate received dense fallback credit")
        counts = capability.get("scheduled_counts")
        if not isinstance(counts, dict) or sum(counts.values()) != 49:
            raise ValueError("Tier 1 candidate does not cover 49 real weight operators")
        metrics = evaluation.get("metrics")
        if not isinstance(metrics, dict) or metrics.get("artifact_bytes") != actual_bytes:
            raise ValueError("Tier 1 fitness bytes differ from artifact bytes")
        for name in ("kl_divergence", "tok_per_s", "fitness"):
            value = metrics.get(name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"Tier 1 metric is non-finite: {name}")
        if metrics["kl_divergence"] < 0 or metrics["tok_per_s"] <= 0:
            raise ValueError("Tier 1 KL or speed is outside its valid domain")
        expected_fitness = (
            math.log2(source["bytes"] / actual_bytes)
            + 0.5 * math.log2(metrics["tok_per_s"] / stage1_reference["tok_per_s"])
            - 2.0 * metrics["kl_divergence"]
        )
        if not math.isclose(metrics["fitness"], expected_fitness, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Tier 1 fitness does not match actual bytes and KL")
        if not isinstance(evaluation.get("node_specs"), dict) or len(evaluation["node_specs"]) == 0:
            raise ValueError("Tier 1 candidate node specs are missing")
        by_fingerprint[evaluation["schedule_fingerprint"]] = evaluation

    stage1_champion = report.get("stage1_champion")
    expected_champion = max(
        evaluations,
        key=lambda item: (item["metrics"]["fitness"], item["schedule_fingerprint"]),
    )
    if (
        not isinstance(stage1_champion, dict)
        or stage1_champion.get("schedule_fingerprint") != expected_champion["schedule_fingerprint"]
        or stage1_champion.get("metrics") != expected_champion["metrics"]
    ):
        raise ValueError("Tier 1 Stage 1 champion is not the maximum-fitness candidate")

    comparison = report.get("uniform_int4_comparison")
    if not isinstance(comparison, dict):
        raise ValueError("Tier 1 uniform INT4 comparison is missing")
    if comparison.get("baseline_report_sha256") != baseline_report["sha256"]:
        raise ValueError("Tier 1 uniform INT4 baseline identity is not bound to Stage 2 provenance")
    if (
        comparison.get("baseline_artifact_bytes") != committed_uniform4.get("artifact_bytes")
        or comparison.get("baseline_kl_divergence") != committed_uniform4.get("kl_divergence")
    ):
        raise ValueError("Tier 1 comparison does not match the committed baseline")
    dominating = comparison.get("dominating_schedule_fingerprints")
    if not isinstance(dominating, list) or not dominating:
        raise ValueError("Tier 1 measured dominance set is empty")
    for fingerprint in dominating:
        candidate = by_fingerprint.get(fingerprint)
        if candidate is None or len(set(candidate["node_specs"].values())) <= 1:
            raise ValueError("Tier 1 dominance claim is not a non-uniform schedule")
        metrics = candidate["metrics"]
        no_worse = (
            metrics["artifact_bytes"] <= comparison["baseline_artifact_bytes"]
            and metrics["kl_divergence"] <= comparison["baseline_kl_divergence"]
        )
        strict = (
            metrics["artifact_bytes"] < comparison["baseline_artifact_bytes"]
            or metrics["kl_divergence"] < comparison["baseline_kl_divergence"]
        )
        if not no_worse or not strict:
            raise ValueError("Tier 1 measured dominance claim is false")

    stage2 = report.get("stage2_frontier")
    if not isinstance(stage2, list) or len(stage2) != int(config["stage2_frontier_candidates"]):
        raise ValueError("Tier 1 Stage 2 frontier result count is incomplete")
    if any(item.get("schedule_fingerprint") not in by_fingerprint for item in stage2):
        raise ValueError("Tier 1 Stage 2 result does not name an evaluated schedule")
    stage2_by_fingerprint: dict[str, dict[str, Any]] = {}
    for item in stage2:
        fingerprint = item["schedule_fingerprint"]
        metrics = item.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError("Tier 1 Stage 2 metrics are missing")
        for name in ("perplexity", "kl_divergence", "tok_per_s", "peak_ram_bytes"):
            value = metrics.get(name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"Tier 1 Stage 2 metric is invalid: {name}")
        if (
            metrics["perplexity"] <= 0
            or metrics["kl_divergence"] < 0
            or metrics["tok_per_s"] <= 0
            or metrics["peak_ram_bytes"] <= 0
        ):
            raise ValueError("Tier 1 Stage 2 metric is outside its valid domain")
        runtime = item.get("runtime")
        runtime_valid = (
            isinstance(runtime, dict)
            and runtime.get("accepted") is True
            and runtime.get("providers") == ["CPUExecutionProvider"]
            and runtime.get("inputs") == 26
            and runtime.get("outputs") == 25
            and runtime.get("zero_length_past_validated") is True
        )
        evaluation = by_fingerprint[fingerprint]
        computed = full_fitness(
            source_bytes=source["bytes"],
            artifact_bytes=evaluation["metrics"]["artifact_bytes"],
            candidate_tok_per_s=metrics["tok_per_s"],
            reference_tok_per_s=stage2_reference_metrics["tok_per_s"],
            kl_divergence=metrics["kl_divergence"],
            candidate_perplexity=metrics["perplexity"],
            reference_perplexity=stage2_reference_metrics["perplexity"],
            peak_ram_bytes=metrics["peak_ram_bytes"],
            max_peak_ram_bytes=int(config["max_peak_ram_bytes"]),
            runtime_valid=runtime_valid,
        )
        expected_full = {
            "fitness": "-inf" if computed.hard_rejected else computed.fitness,
            "size_term": computed.size_term,
            "speed_term": computed.speed_term,
            "kl_term": computed.kl_term,
            "perplexity_penalty": computed.perplexity_penalty,
            "perplexity_degradation_percent": computed.perplexity_degradation_percent,
            "hard_rejected": computed.hard_rejected,
            "rejection_reasons": list(computed.rejection_reasons),
        }
        if item.get("full_fitness") != expected_full:
            raise ValueError("Tier 1 Stage 2 full fitness or hard-rejection decision changed")
        stage2_by_fingerprint[fingerprint] = item

    archive = report.get("stage2_archive")
    if not isinstance(archive, list) or not archive:
        raise ValueError("Tier 1 Stage 2 archive status is missing")
    archive_fingerprints = [item.get("schedule_fingerprint") for item in archive]
    if len(archive_fingerprints) != len(set(archive_fingerprints)):
        raise ValueError("Tier 1 Stage 2 archive contains duplicate schedules")
    for item in archive:
        fingerprint = item.get("schedule_fingerprint")
        if fingerprint not in by_fingerprint:
            raise ValueError("Tier 1 Stage 2 archive names an unknown schedule")
        measured = stage2_by_fingerprint.get(fingerprint)
        expected_status = (
            "provisional"
            if measured is None
            else "hard-rejected"
            if measured["full_fitness"]["hard_rejected"]
            else "accepted"
        )
        if item.get("validation_status") != expected_status:
            raise ValueError("Tier 1 Stage 2 archive validation status changed")

    accepted_dominators = [
        stage2_by_fingerprint[fingerprint]
        for fingerprint in dominating
        if fingerprint in stage2_by_fingerprint
        and not stage2_by_fingerprint[fingerprint]["full_fitness"]["hard_rejected"]
    ]
    if not accepted_dominators:
        raise ValueError("Tier 1 has no Stage 2-valid non-uniform committed-baseline dominator")
    expected_final = max(
        accepted_dominators,
        key=lambda item: (item["full_fitness"]["fitness"], item["schedule_fingerprint"]),
    )
    champion = report.get("champion")
    final_evaluation = by_fingerprint[expected_final["schedule_fingerprint"]]
    if (
        not isinstance(champion, dict)
        or champion.get("schedule_fingerprint") != expected_final["schedule_fingerprint"]
        or champion.get("stage1_metrics") != final_evaluation["metrics"]
        or champion.get("stage2_metrics") != expected_final["metrics"]
        or champion.get("full_fitness") != expected_final["full_fitness"]
    ):
        raise ValueError("Tier 1 final champion is not the best Stage 2-valid dominator")
