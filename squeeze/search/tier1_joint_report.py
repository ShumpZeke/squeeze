from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.search.tier1_gguf import compute_candidate_fitness, GGUFSchedule
from squeeze.search.tier1_gguf_report import _decode_protocol, _load_guard
from squeeze.search.tier1_joint import build_joint_schedules, GGUFJointSchedule


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TOOLCHAIN_RECEIPTS = {
    "binary_archive",
    "source_archive",
    "quantizer",
    "perplexity",
    "bench",
    "imatrix",
}


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Tier 1 joint {label} must be a mapping")
    return value


def _receipt(value: object, label: str) -> dict[str, Any]:
    receipt = _mapping(value, f"{label} receipt")
    if not isinstance(receipt.get("path"), str) or not receipt["path"]:
        raise ValueError(f"Tier 1 joint {label} path is invalid")
    if not isinstance(receipt.get("bytes"), int) or receipt["bytes"] <= 0:
        raise ValueError(f"Tier 1 joint {label} bytes are invalid")
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError(f"Tier 1 joint {label} SHA-256 is invalid")
    return receipt


def _finite(value: object, label: str, *, positive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"Tier 1 joint {label} must be finite")
    result = float(value)
    if positive and result <= 0:
        raise ValueError(f"Tier 1 joint {label} must be positive")
    return result


def _close(left: object, right: object, label: str) -> None:
    if not math.isclose(
        _finite(left, label),
        _finite(right, f"recomputed {label}"),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(f"Tier 1 joint {label} does not recompute")


def _display_close(
    left: object,
    right: object,
    label: str,
    *,
    absolute_tolerance: float,
) -> None:
    if not math.isclose(
        _finite(left, label),
        _finite(right, f"recomputed {label}"),
        rel_tol=0.0,
        abs_tol=absolute_tolerance,
    ):
        raise ValueError(f"Tier 1 joint {label} does not match rounded tool output")


def _perplexity(value: object, label: str) -> dict[str, Any]:
    metrics = _mapping(value, f"{label} perplexity")
    ppl = _finite(metrics.get("perplexity"), f"{label} PPL", positive=True)
    reference = _finite(
        metrics.get("reference_perplexity"),
        f"{label} reference PPL",
        positive=True,
    )
    kl = _finite(metrics.get("kl_divergence"), f"{label} KL")
    if kl < 0:
        raise ValueError(f"Tier 1 joint {label} KL is negative")
    expected_ratio = ppl / reference
    # llama-perplexity prints ratio to six decimals and dPPL to four decimals.
    # Propagate the half-unit rounding error of both displayed PPL operands;
    # catastrophic models magnify reference rounding by their large ratio.
    ppl_half_ulp = 5e-7
    reference_half_ulp = 5e-7
    ratio_tolerance = (
        ppl_half_ulp / (reference - reference_half_ulp)
        + ppl
        * reference_half_ulp
        / (reference * (reference - reference_half_ulp))
        + 5e-7
    )
    # The raw PPL pair remains authoritative for fitness recomputation.
    _display_close(
        metrics.get("perplexity_ratio"),
        expected_ratio,
        f"{label} PPL ratio",
        absolute_tolerance=ratio_tolerance,
    )
    _display_close(
        metrics.get("perplexity_degradation_percent"),
        (expected_ratio - 1.0) * 100.0,
        f"{label} PPL degradation",
        absolute_tolerance=ratio_tolerance * 100.0 + 5e-5,
    )
    return metrics


def _decode(
    value: object,
    label: str,
    *,
    require_joint_steady_state: bool = False,
) -> dict[str, Any]:
    decode = _mapping(value, f"{label} decode")
    _finite(decode.get("decode_tok_per_s"), f"{label} speed", positive=True)
    _load_guard(decode.get("load_guard"), f"joint {label}")
    _decode_protocol(decode, f"joint {label}")
    if require_joint_steady_state and decode.get("decode_repetitions") != 100:
        raise ValueError(f"Tier 1 joint {label} is not a 100-repetition steady-state run")
    if require_joint_steady_state:
        runs = decode.get("stability_runs")
        attempts = decode.get("measurement_attempts")
        selected = decode.get("selected_pair_indices")
        tolerance = decode.get("stability_relative_tolerance")
        if (
            not isinstance(runs, list)
            or len(runs) != 3
            or attempts != len(runs)
            or tolerance != 0.02
            or decode.get("stability_selection_rule")
            != "minimum-relative-spread-among-three"
        ):
            raise ValueError(f"Tier 1 joint {label} stability protocol is invalid")
        for index, session_value in enumerate(runs):
            session = _mapping(session_value, f"{label} stability run {index}")
            _finite(
                session.get("decode_tok_per_s"),
                f"{label} stability run {index} speed",
                positive=True,
            )
            if session.get("decode_repetitions") != 100:
                raise ValueError(f"Tier 1 joint {label} stability repetition count drifted")
            _load_guard(
                session.get("load_guard"),
                f"joint {label} stability run {index}",
            )
            _decode_protocol(session, f"joint {label} stability run {index}")
        pairs = [
            (
                abs(runs[left]["decode_tok_per_s"] - runs[right]["decode_tok_per_s"])
                / max(
                    abs(runs[left]["decode_tok_per_s"]),
                    abs(runs[right]["decode_tok_per_s"]),
                ),
                left,
                right,
            )
            for left in range(len(runs))
            for right in range(left + 1, len(runs))
        ]
        spread, left_index, right_index = min(pairs)
        if selected != [left_index, right_index]:
            raise ValueError(f"Tier 1 joint {label} stable-pair selection drifted")
        left = runs[left_index]["decode_tok_per_s"]
        right = runs[right_index]["decode_tok_per_s"]
        spread = abs(left - right) / max(abs(left), abs(right))
        _close(
            decode.get("selected_pair_relative_spread"),
            spread,
            f"{label} stable-pair spread",
        )
        _close(
            decode.get("decode_tok_per_s"),
            (left + right) / 2.0,
            f"{label} stable-pair mean speed",
        )
        if spread > tolerance:
            raise ValueError(f"Tier 1 joint {label} stable pair exceeds 2%")
        selected_session = runs[right_index]
        for field in (
            "decode_tokens",
            "peak_process_tree_ram_bytes",
            "elapsed_seconds",
            "stdout_sha256",
            "stderr_sha256",
            "load_guard",
            "cpu_affinity",
            "priority_class",
            "decode_repetitions",
        ):
            if decode.get(field) != selected_session.get(field):
                raise ValueError(
                    f"Tier 1 joint {label} summary is not bound to its selected session"
                )
    return decode


def _runtime(
    value: object,
    label: str,
    *,
    require_joint_steady_state: bool = False,
) -> dict[str, Any]:
    runtime = _mapping(value, f"{label} runtime")
    if runtime.get("engine") != "llama.cpp" or runtime.get("accepted") is not True:
        raise ValueError(f"Tier 1 joint {label} runtime is not a valid llama.cpp run")
    _decode(
        runtime.get("decode"),
        label,
        require_joint_steady_state=require_joint_steady_state,
    )
    peak = runtime.get("peak_process_tree_ram_bytes")
    if not isinstance(peak, int) or isinstance(peak, bool) or peak <= 0:
        raise ValueError(f"Tier 1 joint {label} peak RAM is invalid")
    return runtime


def _dominates(candidate: dict[str, Any], comparator: dict[str, Any]) -> bool:
    candidate_bytes = candidate["artifact"]["bytes"]
    candidate_kl = candidate["perplexity"]["kl_divergence"]
    comparator_bytes = comparator["artifact"]["bytes"]
    comparator_kl = comparator["perplexity"]["kl_divergence"]
    return (
        candidate_bytes <= comparator_bytes
        and candidate_kl <= comparator_kl
        and (candidate_bytes < comparator_bytes or candidate_kl < comparator_kl)
    )


def validate_tier1_joint_report(report: dict[str, Any]) -> None:
    if (
        report.get("schema_version") != 2
        or report.get("milestone") != "M6-tier1-joint-kill-test"
    ):
        raise ValueError("Tier 1 joint report schema or milestone is invalid")

    model = _mapping(report.get("model"), "model")
    if (
        model.get("source_block_count") != 12
        or model.get("candidate_block_count") != 11
        or model.get("target_runtime") != "llama.cpp-cpu"
    ):
        raise ValueError("Tier 1 joint model/drop dimensions are invalid")

    provenance = _mapping(report.get("provenance"), "provenance")
    components = _mapping(
        provenance.get("evaluation_identity_components"), "identity components"
    )
    expected_identity = hashlib.sha256(canonical_json_bytes(components)).hexdigest()
    if provenance.get("evaluation_identity") != expected_identity:
        raise ValueError("Tier 1 joint evaluation identity does not recompute")
    evidence_commit = provenance.get("git_commit")
    if not isinstance(evidence_commit, str) or re.fullmatch(
        r"[0-9a-f]{40}", evidence_commit
    ) is None:
        raise ValueError("Tier 1 joint evidence Git commit is invalid")
    measurement_commit = provenance.get("measurement_git_commit")
    if not isinstance(measurement_commit, str) or re.fullmatch(
        r"[0-9a-f]{40}", measurement_commit
    ) is None:
        raise ValueError("Tier 1 joint measurement Git commit is invalid")
    if provenance.get("config_snapshot") != components.get("config"):
        raise ValueError("Tier 1 joint config snapshot is absent from evaluator identity")

    toolchain = _mapping(report.get("toolchain"), "toolchain")
    tool_receipts = _mapping(toolchain.get("receipts"), "toolchain receipts")
    if set(tool_receipts) != _TOOLCHAIN_RECEIPTS:
        raise ValueError("Tier 1 joint toolchain receipt set is incomplete")
    for name, receipt in tool_receipts.items():
        _receipt(receipt, f"toolchain {name}")

    reference = _mapping(report.get("reference"), "reference")
    source = _receipt(reference.get("source_fp16"), "FP16 source")
    probe = _receipt(reference.get("probe"), "probe")
    base_logits = _receipt(reference.get("base_logits"), "base logits")
    per_layer_report = _receipt(reference.get("per_layer_report"), "per-layer report")
    structural_report = _receipt(
        reference.get("structural_search_report"), "structural search report"
    )
    reference_decode = _decode(
        reference.get("fp16_decode"),
        "FP16 reference",
        require_joint_steady_state=True,
    )
    reference_perplexity = _perplexity(
        reference.get("fp16_perplexity"),
        "FP16 reference",
    )
    reference_speed = _finite(
        reference_decode.get("decode_tok_per_s"), "FP16 speed", positive=True
    )

    anchors = report.get("same_runtime_anchors")
    if not isinstance(anchors, list) or [
        anchor.get("variant_id") for anchor in anchors
    ] != ["FP16", "Q8_0", "Q4_0", "Q4_K_M"]:
        raise ValueError("Tier 1 joint same-runtime anchor set is incomplete")
    anchor_by_id: dict[str, dict[str, Any]] = {}
    for anchor in anchors:
        variant = anchor["variant_id"]
        artifact = _receipt(anchor.get("artifact"), f"{variant} anchor artifact")
        quantization = _mapping(
            anchor.get("quantization"), f"{variant} anchor quantization"
        )
        if variant == "FP16":
            if (
                artifact != source
                or quantization
                != {
                    "quant_type": "F16",
                    "manual_override_count": 0,
                    "source_reused": True,
                }
            ):
                raise ValueError("Tier 1 joint FP16 anchor is not the bound source")
        elif (
            quantization.get("quant_type") != variant
            or quantization.get("manual_override_count") != 0
        ):
            raise ValueError(f"Tier 1 joint {variant} anchor quantization is invalid")
        _perplexity(anchor.get("perplexity"), f"{variant} anchor")
        _runtime(
            anchor.get("runtime"),
            f"{variant} anchor",
            require_joint_steady_state=True,
        )
        anchor_by_id[variant] = anchor
    if (
        reference_decode != anchor_by_id["FP16"]["runtime"]["decode"]
        or reference_perplexity != anchor_by_id["FP16"]["perplexity"]
    ):
        raise ValueError("Tier 1 joint FP16 reference is not bound to its anchor")

    comparators = report.get("same_runtime_uniform4")
    expected_comparators = [anchor_by_id["Q4_0"], anchor_by_id["Q4_K_M"]]
    if not isinstance(comparators, list) or comparators != expected_comparators:
        raise ValueError("Tier 1 joint uniform-4 comparator set is incomplete")
    if {item.get("variant_id") for item in comparators} != {"Q4_0", "Q4_K_M"}:
        raise ValueError("Tier 1 joint uniform-4 comparator identities are invalid")
    for comparator in comparators:
        variant = comparator["variant_id"]
        _receipt(comparator.get("artifact"), f"{variant} comparator artifact")
        quantization = _mapping(
            comparator.get("quantization"), f"{variant} comparator quantization"
        )
        if (
            quantization.get("quant_type") != variant
            or quantization.get("manual_override_count") != 0
        ):
            raise ValueError("Tier 1 joint uniform-4 comparator quantization is invalid")
        _perplexity(comparator.get("perplexity"), f"{variant} comparator")
        _runtime(
            comparator.get("runtime"),
            f"{variant} comparator",
            require_joint_steady_state=True,
        )

    calibrated = _mapping(report.get("calibrated_baseline"), "calibrated baseline")
    if calibrated.get("method") != "llama.cpp-imatrix-calibrated-Q4_K_M":
        raise ValueError("Tier 1 joint calibrated baseline method is invalid")
    calibration = _mapping(
        calibrated.get("calibration_protocol"), "calibrated calibration protocol"
    )
    if (
        calibration.get("probe_sha256") != probe["sha256"]
        or calibration.get("chunks") != 16
        or calibration.get("context_tokens") != 512
        or calibration.get("process_output") is not True
    ):
        raise ValueError("Tier 1 joint calibrated protocol is invalid")
    imatrix = _receipt(calibrated.get("imatrix"), "calibrated imatrix")
    _receipt(calibrated.get("artifact"), "calibrated artifact")
    calibrated_quant = _mapping(
        calibrated.get("quantization"), "calibrated quantization"
    )
    if (
        calibrated_quant.get("quant_type") != "Q4_K_M"
        or calibrated_quant.get("imatrix_sha256") != imatrix["sha256"]
        or calibrated_quant.get("manual_override_count") != 0
    ):
        raise ValueError("Tier 1 joint calibrated quantization receipt is invalid")
    calibrated_ppl = _perplexity(
        calibrated.get("perplexity"), "calibrated baseline"
    )
    calibrated_runtime = _runtime(
        calibrated.get("runtime"),
        "calibrated baseline",
        require_joint_steady_state=True,
    )
    calibrated_decode = calibrated_runtime["decode"]

    dynamic = _mapping(report.get("dynamic_baseline"), "dynamic baseline")
    if (
        dynamic.get("method") != "evopress-style-exhaustive-per-layer-GGUF"
        or dynamic.get("equivalence_scope")
        != "model-level non-uniform allocation proxy; not the EvoPress implementation"
        or dynamic.get("selection_rationale")
        != (
            "exhaustive evaluation of all 12 protected-block allocations selects the "
            "exact optimum inside the smallest deployable Tier-1 non-uniform GGUF family"
        )
    ):
        raise ValueError("Tier 1 joint dynamic baseline scope is invalid")
    dynamic_selection = _mapping(
        dynamic.get("selection_protocol"), "dynamic selection protocol"
    )
    dynamic_schedule = GGUFSchedule(
        **dict(_mapping(dynamic_selection.get("source_schedule"), "dynamic schedule"))
    )
    if (
        dynamic_selection.get("candidate_count") != 12
        or not isinstance(dynamic_selection.get("hard_gate_valid_count"), int)
        or not 1 <= dynamic_selection["hard_gate_valid_count"] <= 12
        or dynamic_selection.get("objective")
        != "maximum-frozen-full-fitness-then-fingerprint"
        or dynamic_selection.get("source_schedule_fingerprint")
        != dynamic_schedule.fingerprint()
    ):
        raise ValueError("Tier 1 joint dynamic selection protocol is invalid")
    feasibility = _mapping(
        dynamic.get("evopress_feasibility"), "EvoPress feasibility"
    )
    remaining_budget = _finite(
        feasibility.get("remaining_project_budget_gib"),
        "remaining project budget",
        positive=True,
    )
    if (
        feasibility.get("official_repository")
        != "https://github.com/IST-DASLab/EvoPress"
        or feasibility.get("official_paper") != "https://arxiv.org/abs/2410.14649"
        or feasibility.get("official_calibration_tokens") != 8_000_000
        or feasibility.get("official_database_storage_gb_range") != [100, 200]
        or feasibility.get("official_database_min_gib")
        != 100_000_000_000 / (1024**3)
        or remaining_budget >= feasibility["official_database_min_gib"]
        or feasibility.get("direct_reproduction_excluded") is not True
        or feasibility.get("reason")
        != (
            "the official 100-200 GB quantization database exceeds the "
            "remaining frozen 100 GiB project budget"
        )
    ):
        raise ValueError("Tier 1 joint EvoPress feasibility claim is invalid")
    _receipt(dynamic.get("artifact"), "dynamic artifact")
    dynamic_quant = _mapping(dynamic.get("quantization"), "dynamic quantization")
    if (
        dynamic_quant.get("manual_override_count") != 4
        or dynamic_quant.get("protected_block_marker")
        != f"blk.{dynamic_schedule.protected_block}."
    ):
        raise ValueError("Tier 1 joint dynamic quantization receipt is invalid")
    dynamic_ppl = _perplexity(dynamic.get("perplexity"), "dynamic baseline")
    dynamic_runtime = _runtime(
        dynamic.get("runtime"),
        "dynamic baseline",
        require_joint_steady_state=True,
    )
    dynamic_decode = dynamic_runtime["decode"]

    expected_components = {
        "config": provenance["config_snapshot"],
        "measurement_git_commit": measurement_commit,
        "source_fp16": source,
        "probe": probe,
        "base_logits": base_logits,
        "per_layer_report": per_layer_report,
        "structural_search_report": structural_report,
        "toolchain_receipts": tool_receipts,
        "same_runtime_anchors": anchors,
        "same_runtime_uniform4": comparators,
        "calibrated_baseline": calibrated,
        "dynamic_baseline": dynamic,
    }
    for key in expected_components:
        if key not in components:
            label = key.replace("_", " ")
            raise ValueError(
                f"Tier 1 joint {label} is absent from evaluator identity"
            )
    if components != expected_components:
        raise ValueError("Tier 1 joint evaluator identity components do not match the report")

    search = _mapping(report.get("search"), "search")
    if (
        search.get("method") != "exhaustive-physical-drop-plus-protected-precision"
        or search.get("candidate_count") != 12
        or search.get("source_block_count") != 12
        or search.get("candidate_block_count") != 11
        or search.get("drop_choices") != list(range(12))
    ):
        raise ValueError("Tier 1 joint search coverage contract is invalid")

    acceptance = _mapping(report.get("acceptance"), "acceptance")
    if acceptance.get("perplexity_hard_gate_percent") != 10.0:
        raise ValueError("Tier 1 joint PPL hard gate drifted")
    ram_budget = acceptance.get("peak_ram_budget_bytes")
    if not isinstance(ram_budget, int) or isinstance(ram_budget, bool) or ram_budget <= 0:
        raise ValueError("Tier 1 joint RAM budget is invalid")

    candidates = report.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 12:
        raise ValueError("Tier 1 joint candidate set is incomplete")
    expected_schedules = {
        item.fingerprint(): item for item in build_joint_schedules(block_count=12)
    }
    fingerprints: set[str] = set()
    artifact_hashes: set[str] = set()
    prune_hashes: set[str] = set()
    eligible: list[dict[str, Any]] = []
    research_eligible: list[dict[str, Any]] = []
    calibrated_eligible: list[dict[str, Any]] = []
    for candidate_value in candidates:
        candidate = _mapping(candidate_value, "candidate")
        payload = dict(_mapping(candidate.get("schedule"), "schedule"))
        remapped = payload.pop("remapped_protected_block", None)
        schedule = GGUFJointSchedule(**payload)
        if remapped != schedule.remapped_protected_block:
            raise ValueError("Tier 1 joint protected-block remap is invalid")
        fingerprint = schedule.fingerprint()
        if (
            candidate.get("schedule_fingerprint") != fingerprint
            or fingerprint in fingerprints
            or fingerprint not in expected_schedules
        ):
            raise ValueError("Tier 1 joint schedule fingerprint is invalid or duplicated")
        fingerprints.add(fingerprint)

        artifact = _receipt(candidate.get("artifact"), "candidate artifact")
        if artifact["sha256"] in artifact_hashes:
            raise ValueError("Tier 1 joint physical candidate artifacts are duplicated")
        artifact_hashes.add(artifact["sha256"])
        prune = _mapping(candidate.get("prune_transform"), "prune transform")
        if (
            prune.get("dropped_block") != schedule.dropped_block
            or prune.get("source_block_count") != 12
            or prune.get("output_block_count") != 11
            or prune.get("dropped_tensor_count") != 12
            or not isinstance(prune.get("retained_tensor_count"), int)
            or prune["retained_tensor_count"] <= 0
            or not isinstance(prune.get("bytes"), int)
            or prune["bytes"] <= 0
        ):
            raise ValueError("Tier 1 joint physical prune receipt is invalid")
        prune_hash = prune.get("sha256")
        if (
            not isinstance(prune_hash, str)
            or _SHA256.fullmatch(prune_hash) is None
            or prune_hash in prune_hashes
        ):
            raise ValueError("Tier 1 joint transient pruned-source hash is invalid or duplicated")
        prune_hashes.add(prune_hash)

        quantization = _mapping(candidate.get("quantization"), "quantization")
        if (
            quantization.get("base_quant") != schedule.base_quant
            or quantization.get("output_quant") != schedule.output_quant
            or quantization.get("protected_quant") != schedule.protected_quant
            or quantization.get("manual_override_count") != 4
            or quantization.get("protected_block_marker")
            != f"blk.{schedule.remapped_protected_block}."
        ):
            raise ValueError("Tier 1 joint precision override receipt is invalid")
        perplexity = _perplexity(candidate.get("perplexity"), "candidate")
        candidate_ppl = perplexity["perplexity"]
        reference_ppl = perplexity["reference_perplexity"]
        kl = perplexity["kl_divergence"]
        runtime = _mapping(candidate.get("runtime"), "candidate runtime")
        if runtime.get("engine") != "llama.cpp":
            raise ValueError("Tier 1 joint candidate runtime engine is invalid")
        decode = _decode(
            runtime.get("decode"),
            "candidate",
            require_joint_steady_state=True,
        )
        speed = decode["decode_tok_per_s"]
        peak_ram = runtime.get("peak_process_tree_ram_bytes")
        if not isinstance(peak_ram, int) or isinstance(peak_ram, bool) or peak_ram <= 0:
            raise ValueError("Tier 1 joint candidate peak RAM is invalid")
        runtime_valid = (
            quantization["manual_override_count"] == 4
            and speed > 0
            and candidate_ppl > 0
            and peak_ram <= ram_budget
        )
        if runtime.get("accepted") is not runtime_valid:
            raise ValueError("Tier 1 joint candidate runtime acceptance does not recompute")
        recomputed = compute_candidate_fitness(
            source_bytes=source["bytes"],
            artifact_bytes=artifact["bytes"],
            candidate_tok_per_s=speed,
            reference_tok_per_s=reference_speed,
            kl_divergence=kl,
            candidate_perplexity=candidate_ppl,
            reference_perplexity=reference_ppl,
            peak_ram_bytes=peak_ram,
            max_peak_ram_bytes=ram_budget,
            runtime_valid=runtime_valid,
        )
        fitness = _mapping(candidate.get("full_fitness"), "full fitness")
        if fitness.get("hard_rejected") != recomputed["hard_rejected"]:
            raise ValueError("Tier 1 joint hard rejection does not recompute")
        if fitness.get("rejection_reasons") != recomputed["rejection_reasons"]:
            raise ValueError("Tier 1 joint hard-rejection reasons do not recompute")
        if recomputed["hard_rejected"]:
            if fitness.get("fitness") != "-inf":
                raise ValueError("Tier 1 joint rejected fitness is not negative infinity")
        else:
            _close(fitness.get("fitness"), recomputed["fitness"], "fitness")
        for term in (
            "size_term",
            "speed_term",
            "kl_term",
            "perplexity_penalty",
            "perplexity_degradation_percent",
        ):
            _close(fitness.get(term), recomputed[term], term)

        dominates = sorted(
            comparator["variant_id"]
            for comparator in comparators
            if _dominates(candidate, comparator)
        )
        if candidate.get("dominates_same_runtime_uniform4") != dominates:
            raise ValueError("Tier 1 joint uniform-4 dominance does not recompute")
        dynamic_value = (
            artifact["bytes"] <= dynamic["artifact"]["bytes"]
            and kl <= dynamic_ppl["kl_divergence"]
            and speed >= dynamic_decode["decode_tok_per_s"]
            and (
                artifact["bytes"] < dynamic["artifact"]["bytes"]
                or kl < dynamic_ppl["kl_divergence"]
                or speed > dynamic_decode["decode_tok_per_s"]
            )
        )
        if candidate.get("matches_or_beats_dynamic_baseline") is not dynamic_value:
            raise ValueError("Tier 1 joint dynamic-baseline claim does not recompute")
        calibrated_value = (
            artifact["bytes"] <= calibrated["artifact"]["bytes"]
            and kl <= calibrated_ppl["kl_divergence"]
            and speed >= calibrated_decode["decode_tok_per_s"]
            and (
                artifact["bytes"] < calibrated["artifact"]["bytes"]
                or kl < calibrated_ppl["kl_divergence"]
                or speed > calibrated_decode["decode_tok_per_s"]
            )
        )
        if candidate.get("matches_or_beats_calibrated_baseline") is not calibrated_value:
            raise ValueError("Tier 1 joint calibrated-baseline claim does not recompute")
        if dominates and not recomputed["hard_rejected"]:
            eligible.append(candidate)
            if dynamic_value:
                research_eligible.append(candidate)
            if calibrated_value:
                calibrated_eligible.append(candidate)

    if fingerprints != set(expected_schedules):
        raise ValueError("Tier 1 joint search did not cover every physical drop choice")
    expected_eligible = sorted(item["schedule_fingerprint"] for item in eligible)
    if acceptance.get("eligible_candidate_fingerprints") != expected_eligible:
        raise ValueError("Tier 1 joint eligible set does not recompute")
    expected_research = sorted(
        item["schedule_fingerprint"] for item in research_eligible
    )
    if acceptance.get("research_value_candidate_fingerprints") != expected_research:
        raise ValueError("Tier 1 joint research-value set does not recompute")
    if acceptance.get("uniform_frontier_status") != (
        "passed" if eligible else "failed"
    ):
        raise ValueError("Tier 1 joint uniform-frontier status does not recompute")
    if acceptance.get("dynamic_baseline_status") != (
        "passed" if research_eligible else "failed"
    ):
        raise ValueError("Tier 1 joint dynamic-baseline status does not recompute")
    if acceptance.get("calibrated_baseline_status") != (
        "passed" if calibrated_eligible else "failed"
    ):
        raise ValueError("Tier 1 joint calibrated-baseline status does not recompute")
    if acceptance.get("highest_risk_assumption_status") != (
        "supported" if research_eligible else "failed"
    ):
        raise ValueError("Tier 1 joint highest-risk assumption status does not recompute")

    expected_status = "accepted" if eligible else "gate-failed"
    if report.get("status") != expected_status:
        raise ValueError("Tier 1 joint status does not recompute")
    champion = report.get("champion")
    if not eligible:
        if champion is not None:
            raise ValueError("Tier 1 joint gate-failed report cannot claim a champion")
        if not isinstance(acceptance.get("failure_reason"), str):
            raise ValueError("Tier 1 joint gate failure is missing its reason")
    else:
        if acceptance.get("failure_reason") is not None:
            raise ValueError("Tier 1 joint accepted report cannot contain a failure reason")
        expected = max(
            eligible,
            key=lambda item: (
                item["full_fitness"]["fitness"],
                item["schedule_fingerprint"],
            ),
        )
        if champion != expected:
            raise ValueError("Tier 1 joint champion does not recompute")
    if "immutable_snapshot" in report:
        _receipt(report["immutable_snapshot"], "immutable snapshot")
