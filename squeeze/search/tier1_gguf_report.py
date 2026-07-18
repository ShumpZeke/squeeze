from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.search.tier1_gguf import GGUFSchedule, compute_candidate_fitness


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"GGUF Tier 1 {label} must be a mapping")
    return value


def _finite(value: object, label: str, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"GGUF Tier 1 {label} must be finite")
    result = float(value)
    if positive and result <= 0:
        raise ValueError(f"GGUF Tier 1 {label} must be positive")
    return result


def _receipt(value: object, label: str) -> dict[str, Any]:
    receipt = _mapping(value, label)
    if not isinstance(receipt.get("path"), str) or not receipt["path"]:
        raise ValueError(f"GGUF Tier 1 {label} path is missing")
    if not isinstance(receipt.get("bytes"), int) or receipt["bytes"] <= 0:
        raise ValueError(f"GGUF Tier 1 {label} byte count is invalid")
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError(f"GGUF Tier 1 {label} SHA-256 is invalid")
    return receipt


def _close(left: object, right: object, label: str) -> None:
    a = _finite(left, label)
    b = _finite(right, f"recomputed {label}")
    if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"GGUF Tier 1 {label} does not recompute")


def validate_tier1_gguf_report(report: dict[str, Any]) -> None:
    if report.get("schema_version") != 1:
        raise ValueError("GGUF Tier 1 report schema version is invalid")
    if report.get("milestone") != "M6-tier1-gguf-rescue-search":
        raise ValueError("GGUF Tier 1 milestone identity is invalid")

    model = _mapping(report.get("model"), "model")
    block_count = model.get("block_count")
    if not isinstance(block_count, int) or block_count <= 0:
        raise ValueError("GGUF Tier 1 block count is invalid")
    if model.get("target_runtime") != "llama.cpp-cpu":
        raise ValueError("GGUF Tier 1 target runtime is invalid")

    provenance = _mapping(report.get("provenance"), "provenance")
    config = _mapping(provenance.get("config_snapshot"), "config snapshot")
    identity_components = _mapping(
        provenance.get("evaluation_identity_components"),
        "evaluation identity components",
    )
    expected_identity = hashlib.sha256(canonical_json_bytes(identity_components)).hexdigest()
    if provenance.get("evaluation_identity") != expected_identity:
        raise ValueError("GGUF Tier 1 evaluation identity does not recompute")
    if not isinstance(provenance.get("git_commit"), str) or not provenance["git_commit"]:
        raise ValueError("GGUF Tier 1 Git commit is missing")
    if not isinstance(provenance.get("seed"), int):
        raise ValueError("GGUF Tier 1 seed is invalid")

    toolchain = _mapping(report.get("toolchain"), "toolchain")
    if not isinstance(toolchain.get("release"), str) or not toolchain["release"]:
        raise ValueError("GGUF Tier 1 llama.cpp release is missing")
    receipts = _mapping(toolchain.get("receipts"), "toolchain receipts")
    for name in ("binary_archive", "source_archive", "quantizer", "perplexity", "bench"):
        _receipt(receipts.get(name), f"toolchain {name}")

    reference = _mapping(report.get("reference"), "reference")
    source = _receipt(reference.get("source_fp16"), "FP16 source")
    _receipt(reference.get("probe"), "probe")
    _receipt(reference.get("base_logits"), "base logits")
    reference_decode = _mapping(reference.get("fp16_decode"), "FP16 decode")
    reference_tok_per_s = _finite(
        reference_decode.get("decode_tok_per_s"), "FP16 decode throughput", positive=True
    )

    uniform4 = _mapping(report.get("committed_uniform_int4"), "committed uniform INT4")
    _receipt(uniform4.get("baseline_report"), "committed baseline report")
    uniform4_bytes = uniform4.get("artifact_bytes")
    if not isinstance(uniform4_bytes, int) or uniform4_bytes <= 0:
        raise ValueError("GGUF Tier 1 uniform INT4 bytes are invalid")
    uniform4_kl = _finite(uniform4.get("kl_divergence"), "uniform INT4 KL")
    if uniform4_kl < 0:
        raise ValueError("GGUF Tier 1 uniform INT4 KL is negative")

    search = _mapping(report.get("search"), "search")
    if search.get("method") != "exhaustive-single-protected-block":
        raise ValueError("GGUF Tier 1 search method is invalid")
    if search.get("candidate_count") != block_count:
        raise ValueError("GGUF Tier 1 candidate count does not cover every block")

    acceptance = _mapping(report.get("acceptance"), "acceptance")
    if acceptance.get("perplexity_hard_gate_percent") != 10.0:
        raise ValueError("GGUF Tier 1 perplexity hard gate is not frozen at 10%")
    max_peak_ram = acceptance.get("peak_ram_budget_bytes")
    if not isinstance(max_peak_ram, int) or max_peak_ram <= 0:
        raise ValueError("GGUF Tier 1 RAM budget is invalid")

    candidates = report.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != block_count:
        raise ValueError("GGUF Tier 1 candidate list is incomplete")
    fingerprints: set[str] = set()
    protected_blocks: set[int] = set()
    eligible: list[dict[str, Any]] = []
    for candidate in candidates:
        item = _mapping(candidate, "candidate")
        schedule_payload = _mapping(item.get("schedule"), "candidate schedule")
        schedule = GGUFSchedule(**schedule_payload)
        fingerprint = schedule.fingerprint()
        if item.get("schedule_fingerprint") != fingerprint:
            raise ValueError("GGUF Tier 1 schedule fingerprint does not recompute")
        if fingerprint in fingerprints:
            raise ValueError("GGUF Tier 1 contains a duplicate schedule")
        fingerprints.add(fingerprint)
        protected_blocks.add(schedule.protected_block)

        artifact = _receipt(item.get("artifact"), "candidate artifact")
        quantization = _mapping(item.get("quantization"), "candidate quantization")
        if quantization.get("manual_override_count") != 4:
            raise ValueError("GGUF Tier 1 candidate did not protect four block tensors")
        if quantization.get("protected_block_marker") != f"blk.{schedule.protected_block}.":
            raise ValueError("GGUF Tier 1 quantization marker does not match its schedule")

        perplexity = _mapping(item.get("perplexity"), "candidate perplexity")
        candidate_ppl = _finite(perplexity.get("perplexity"), "candidate perplexity", positive=True)
        reference_ppl = _finite(
            perplexity.get("reference_perplexity"),
            "candidate reference perplexity",
            positive=True,
        )
        kl = _finite(perplexity.get("kl_divergence"), "candidate KL")
        if kl < 0:
            raise ValueError("GGUF Tier 1 candidate KL is negative")
        runtime = _mapping(item.get("runtime"), "candidate runtime")
        decode = _mapping(runtime.get("decode"), "candidate decode")
        tok_per_s = _finite(decode.get("decode_tok_per_s"), "candidate throughput", positive=True)
        peak_ram = runtime.get("peak_process_tree_ram_bytes")
        if not isinstance(peak_ram, int) or peak_ram < 0:
            raise ValueError("GGUF Tier 1 candidate peak RAM is invalid")
        runtime_valid = runtime.get("accepted") is True

        recomputed = compute_candidate_fitness(
            source_bytes=source["bytes"],
            artifact_bytes=artifact["bytes"],
            candidate_tok_per_s=tok_per_s,
            reference_tok_per_s=reference_tok_per_s,
            kl_divergence=kl,
            candidate_perplexity=candidate_ppl,
            reference_perplexity=reference_ppl,
            peak_ram_bytes=peak_ram,
            max_peak_ram_bytes=max_peak_ram,
            runtime_valid=runtime_valid,
        )
        fitness = _mapping(item.get("full_fitness"), "candidate full fitness")
        if fitness.get("hard_rejected") != recomputed["hard_rejected"]:
            raise ValueError("GGUF Tier 1 hard-rejection status does not recompute")
        if fitness.get("rejection_reasons") != recomputed["rejection_reasons"]:
            raise ValueError("GGUF Tier 1 hard-rejection reasons do not recompute")
        if recomputed["hard_rejected"]:
            if fitness.get("fitness") != "-inf":
                raise ValueError("GGUF Tier 1 rejected fitness must be negative infinity")
        else:
            _close(fitness.get("fitness"), recomputed["fitness"], "candidate fitness")
        for term in (
            "size_term",
            "speed_term",
            "kl_term",
            "perplexity_penalty",
            "perplexity_degradation_percent",
        ):
            _close(fitness.get(term), recomputed[term], term)

        dominates = (
            artifact["bytes"] <= uniform4_bytes
            and kl <= uniform4_kl
            and (artifact["bytes"] < uniform4_bytes or kl < uniform4_kl)
        )
        if item.get("dominates_committed_uniform_int4") != dominates:
            raise ValueError("GGUF Tier 1 dominance claim does not recompute")
        if dominates and not recomputed["hard_rejected"]:
            eligible.append(item)

    if protected_blocks != set(range(block_count)):
        raise ValueError("GGUF Tier 1 search did not cover every protected-block choice")
    expected_eligible = sorted(item["schedule_fingerprint"] for item in eligible)
    if acceptance.get("eligible_candidate_fingerprints") != expected_eligible:
        raise ValueError("GGUF Tier 1 eligible candidate set does not recompute")
    if not eligible:
        raise ValueError("GGUF Tier 1 has no hard-gate-valid uniform-INT4 dominator")
    if acceptance.get("non_uniform") is not True:
        raise ValueError("GGUF Tier 1 non-uniform acceptance claim is missing")
    if acceptance.get("dominates_committed_uniform_int4") is not True:
        raise ValueError("GGUF Tier 1 dominance acceptance claim is missing")

    champion = _mapping(report.get("champion"), "champion")
    expected_champion = max(
        eligible,
        key=lambda item: (
            item["full_fitness"]["fitness"],
            item["schedule_fingerprint"],
        ),
    )
    if champion.get("schedule_fingerprint") != expected_champion["schedule_fingerprint"]:
        raise ValueError("GGUF Tier 1 champion does not recompute")
    if champion.get("protected_block") != expected_champion["schedule"]["protected_block"]:
        raise ValueError("GGUF Tier 1 champion protected block is inconsistent")
    if champion.get("artifact") != expected_champion["artifact"]:
        raise ValueError("GGUF Tier 1 champion artifact is inconsistent")
    if champion.get("full_fitness") != expected_champion["full_fitness"]:
        raise ValueError("GGUF Tier 1 champion fitness is inconsistent")

    if "immutable_snapshot" in report:
        _receipt(report["immutable_snapshot"], "immutable snapshot")
