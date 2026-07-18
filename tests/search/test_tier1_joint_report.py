from copy import deepcopy
import hashlib

import pytest

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.search.tier1_gguf import compute_candidate_fitness, GGUFSchedule
from squeeze.search.tier1_joint import build_joint_schedules
from squeeze.search.tier1_joint_report import _perplexity as validate_perplexity
from squeeze.search.tier1_joint_report import validate_tier1_joint_report


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _receipt(path: str, size: int) -> dict:
    return {"path": path, "bytes": size, "sha256": _sha(path)}


def _load_guard() -> dict:
    return {
        "accepted": True,
        "max_background_cpu_percent": 10.0,
        "samples_required": 3,
        "sample_interval_seconds": 1.0,
        "wait_timeout_seconds": 120.0,
        "observed_samples_percent": [3.0, 2.0, 1.0],
        "accepted_window_percent": [3.0, 2.0, 1.0],
        "waited_seconds": 3.0,
        "cooldown_seconds": 30.0,
    }


def _decode(speed: float) -> dict:
    session = {
        "decode_tok_per_s": speed,
        "decode_tokens": 128,
        "peak_process_tree_ram_bytes": 500_000_000,
        "elapsed_seconds": 2.0,
        "stdout_sha256": _sha(f"stdout-{speed}"),
        "stderr_sha256": _sha(f"stderr-{speed}"),
        "load_guard": _load_guard(),
        "cpu_affinity": [0, 2, 4, 6, 8, 10],
        "priority_class": "high",
        "decode_repetitions": 100,
    }
    return {
        **session,
        "stability_runs": [deepcopy(session), deepcopy(session), deepcopy(session)],
        "selected_pair_indices": [0, 1],
        "selected_pair_relative_spread": 0.0,
        "stability_relative_tolerance": 0.02,
        "measurement_attempts": 3,
        "stability_selection_rule": "minimum-relative-spread-among-three",
    }


def _perplexity(*, ppl: float, kl: float) -> dict:
    reference = 100.0
    return {
        "perplexity": ppl,
        "reference_perplexity": reference,
        "perplexity_ratio": ppl / reference,
        "perplexity_degradation_percent": (ppl / reference - 1.0) * 100.0,
        "kl_divergence": kl,
        "maximum_kl_divergence": kl * 2.0,
        "same_top_probability_percent": 90.0,
        "peak_process_tree_ram_bytes": 400_000_000,
        "elapsed_seconds": 4.0,
        "stdout_sha256": _sha(f"ppl-out-{ppl}-{kl}"),
        "stderr_sha256": _sha(f"ppl-err-{ppl}-{kl}"),
    }


def _runtime(speed: float) -> dict:
    return {
        "accepted": True,
        "engine": "llama.cpp",
        "release": "b10066",
        "decode": _decode(speed),
        "peak_process_tree_ram_bytes": 500_000_000,
    }


def _report() -> dict:
    source = _receipt("artifacts/source-f16.gguf", 326_665_632)
    probe = _receipt("artifacts/probe.txt", 1_000)
    logits = _receipt("artifacts/logits.bin", 10_000)
    per_layer_report = _receipt("reports/tier1-gguf.json", 20_000)
    structural = _receipt("reports/tier1-structure.json", 10_000)
    toolchain = {
        name: _receipt(f"tools/{name}.exe", 1_000)
        for name in ("binary_archive", "source_archive", "quantizer", "perplexity", "bench", "imatrix")
    }
    anchors = []
    for variant, size, ppl, kl, speed in (
        ("FP16", source["bytes"], 100.0, 0.0, 250.0),
        ("Q8_0", 200_000_000, 102.0, 0.01, 275.0),
        ("Q4_0", 150_000_000, 150.0, 0.20, 330.0),
        ("Q4_K_M", 160_000_000, 130.0, 0.10, 300.0),
    ):
        quantization = (
            {"quant_type": "F16", "manual_override_count": 0, "source_reused": True}
            if variant == "FP16"
            else {"quant_type": variant, "manual_override_count": 0}
        )
        anchors.append(
            {
                "variant_id": variant,
                "artifact": source if variant == "FP16" else _receipt(
                    f"artifacts/{variant}.gguf", size
                ),
                "quantization": quantization,
                "perplexity": _perplexity(ppl=ppl, kl=kl),
                "runtime": _runtime(speed),
            }
        )
    anchor_by_id = {anchor["variant_id"]: anchor for anchor in anchors}
    comparators = [anchor_by_id["Q4_0"], anchor_by_id["Q4_K_M"]]
    imatrix = _receipt("artifacts/imatrix.gguf", 50_000)
    calibrated = {
        "method": "llama.cpp-imatrix-calibrated-Q4_K_M",
        "calibration_protocol": {
            "probe_sha256": probe["sha256"],
            "chunks": 16,
            "context_tokens": 512,
            "process_output": True,
        },
        "imatrix": imatrix,
        "artifact": _receipt("artifacts/dynamic-q4km.gguf", 145_000_000),
        "quantization": {
            "quant_type": "Q4_K_M",
            "imatrix_sha256": imatrix["sha256"],
            "manual_override_count": 0,
        },
        "perplexity": _perplexity(ppl=108.0, kl=0.06),
        "runtime": _runtime(290.0),
    }
    dynamic_schedule = {
        "base_quant": "Q5_K_M",
        "output_quant": "q8_0",
        "protected_block": 8,
        "protected_quant": "q8_0",
    }
    dynamic_fingerprint = GGUFSchedule(**dynamic_schedule).fingerprint()
    dynamic = {
        "method": "evopress-style-exhaustive-per-layer-GGUF",
        "equivalence_scope": (
            "model-level non-uniform allocation proxy; not the EvoPress implementation"
        ),
        "selection_rationale": (
            "exhaustive evaluation of all 12 protected-block allocations selects the "
            "exact optimum inside the smallest deployable Tier-1 non-uniform GGUF family"
        ),
        "selection_protocol": {
            "candidate_count": 12,
            "hard_gate_valid_count": 4,
            "objective": "maximum-frozen-full-fitness-then-fingerprint",
            "source_schedule_fingerprint": dynamic_fingerprint,
            "source_schedule": dynamic_schedule,
        },
        "evopress_feasibility": {
            "official_repository": "https://github.com/IST-DASLab/EvoPress",
            "official_paper": "https://arxiv.org/abs/2410.14649",
            "official_calibration_tokens": 8_000_000,
            "official_database_storage_gb_range": [100, 200],
            "official_database_min_gib": 100_000_000_000 / (1024**3),
            "remaining_project_budget_gib": 60.0,
            "direct_reproduction_excluded": True,
            "reason": (
                "the official 100-200 GB quantization database exceeds the "
                "remaining frozen 100 GiB project budget"
            ),
        },
        "artifact": _receipt("artifacts/dynamic-per-layer.gguf", 145_000_000),
        "quantization": {
            "manual_override_count": 4,
            "protected_block_marker": "blk.8.",
        },
        "perplexity": _perplexity(ppl=108.0, kl=0.06),
        "runtime": _runtime(290.0),
    }
    candidates = []
    for index, schedule in enumerate(build_joint_schedules(block_count=12)):
        artifact = _receipt(
            f"artifacts/joint/{schedule.fingerprint()}/model.gguf",
            140_000_000 - index,
        )
        perplexity = _perplexity(ppl=105.0, kl=0.05)
        runtime = _runtime(300.0)
        fitness = compute_candidate_fitness(
            source_bytes=source["bytes"],
            artifact_bytes=artifact["bytes"],
            candidate_tok_per_s=runtime["decode"]["decode_tok_per_s"],
            reference_tok_per_s=250.0,
            kl_divergence=perplexity["kl_divergence"],
            candidate_perplexity=perplexity["perplexity"],
            reference_perplexity=perplexity["reference_perplexity"],
            peak_ram_bytes=runtime["peak_process_tree_ram_bytes"],
            max_peak_ram_bytes=8_589_934_592,
            runtime_valid=True,
        )
        candidates.append(
            {
                "schedule": schedule.canonical_dict(),
                "schedule_fingerprint": schedule.fingerprint(),
                "artifact": artifact,
                "prune_transform": {
                    "source_block_count": 12,
                    "output_block_count": 11,
                    "dropped_block": schedule.dropped_block,
                    "dropped_tensor_count": 12,
                    "retained_tensor_count": 136,
                    "bytes": 312_469_248,
                    "sha256": _sha(f"pruned-{schedule.dropped_block}"),
                },
                "quantization": {
                    "base_quant": "Q4_K_M",
                    "output_quant": "q6_k",
                    "protected_quant": "q8_0",
                    "manual_override_count": 4,
                    "protected_block_marker": f"blk.{schedule.remapped_protected_block}.",
                    "stdout_sha256": _sha(f"quant-out-{index}"),
                    "stderr_sha256": _sha(f"quant-err-{index}"),
                },
                "perplexity": perplexity,
                "runtime": runtime,
                "full_fitness": fitness,
                "dominates_same_runtime_uniform4": ["Q4_0", "Q4_K_M"],
                "matches_or_beats_dynamic_baseline": True,
                "matches_or_beats_calibrated_baseline": True,
            }
        )
    identity_components = {
        "config": {},
        "measurement_git_commit": "1" * 40,
        "source_fp16": source,
        "probe": probe,
        "base_logits": logits,
        "per_layer_report": per_layer_report,
        "structural_search_report": structural,
        "toolchain_receipts": toolchain,
        "same_runtime_anchors": anchors,
        "same_runtime_uniform4": comparators,
        "calibrated_baseline": calibrated,
        "dynamic_baseline": dynamic,
    }
    eligible = sorted(item["schedule_fingerprint"] for item in candidates)
    champion = max(
        candidates,
        key=lambda item: (item["full_fitness"]["fitness"], item["schedule_fingerprint"]),
    )
    return {
        "schema_version": 2,
        "milestone": "M6-tier1-joint-kill-test",
        "status": "accepted",
        "model": {
            "id": "EleutherAI/pythia-160m",
            "revision": "revision",
            "source_block_count": 12,
            "candidate_block_count": 11,
            "target_runtime": "llama.cpp-cpu",
        },
        "provenance": {
            "config_snapshot": {},
            "evaluation_identity_components": identity_components,
            "evaluation_identity": hashlib.sha256(
                canonical_json_bytes(identity_components)
            ).hexdigest(),
            "git_commit": "2" * 40,
            "measurement_git_commit": "1" * 40,
            "seed": 20260718,
        },
        "toolchain": {"release": "b10066", "commit": "commit", "receipts": toolchain},
        "reference": {
            "source_fp16": source,
            "probe": probe,
            "base_logits": logits,
            "per_layer_report": per_layer_report,
            "structural_search_report": structural,
            "fp16_decode": anchor_by_id["FP16"]["runtime"]["decode"],
            "fp16_perplexity": anchor_by_id["FP16"]["perplexity"],
        },
        "same_runtime_anchors": anchors,
        "same_runtime_uniform4": comparators,
        "calibrated_baseline": calibrated,
        "dynamic_baseline": dynamic,
        "search": {
            "method": "exhaustive-physical-drop-plus-protected-precision",
            "candidate_count": 12,
            "source_block_count": 12,
            "candidate_block_count": 11,
            "drop_choices": list(range(12)),
        },
        "candidates": candidates,
        "champion": deepcopy(champion),
        "acceptance": {
            "eligible_candidate_fingerprints": eligible,
            "research_value_candidate_fingerprints": eligible,
            "perplexity_hard_gate_percent": 10.0,
            "peak_ram_budget_bytes": 8_589_934_592,
            "uniform_frontier_status": "passed",
            "dynamic_baseline_status": "passed",
            "calibrated_baseline_status": "passed",
            "highest_risk_assumption_status": "supported",
            "failure_reason": None,
        },
    }


def test_joint_report_recomputes_uniform_and_dynamic_acceptance() -> None:
    validate_tier1_joint_report(_report())


def test_joint_report_accepts_llama_cpp_display_rounding() -> None:
    report = _report()
    metrics = report["same_runtime_uniform4"][0]["perplexity"]
    metrics.update(
        {
            "perplexity": 127.705219,
            "reference_perplexity": 90.636109,
            "perplexity_ratio": 1.408988,
            "perplexity_degradation_percent": 40.8988,
        }
    )
    components = report["provenance"]["evaluation_identity_components"]
    components["same_runtime_uniform4"] = report["same_runtime_uniform4"]
    report["provenance"]["evaluation_identity"] = hashlib.sha256(
        canonical_json_bytes(components)
    ).hexdigest()

    validate_tier1_joint_report(report)


@pytest.mark.parametrize(
    ("ppl", "ratio", "degradation"),
    [
        (117_793.548417, 1_299.631570, 129_863.1570),
        (164_575.099854, 1_815.778524, 181_477.8524),
    ],
)
def test_joint_report_propagates_rounding_for_catastrophic_models(
    ppl: float,
    ratio: float,
    degradation: float,
) -> None:
    validate_perplexity(
        {
            "perplexity": ppl,
            "reference_perplexity": 90.636109,
            "perplexity_ratio": ratio,
            "perplexity_degradation_percent": degradation,
            "kl_divergence": 1.0,
        },
        "catastrophic regression",
    )


def test_joint_report_preserves_a_real_gate_failure_without_champion() -> None:
    report = _report()
    for comparator in report["same_runtime_uniform4"]:
        comparator["artifact"]["bytes"] = 100
    for candidate in report["candidates"]:
        candidate["dominates_same_runtime_uniform4"] = []
    report["status"] = "gate-failed"
    report["champion"] = None
    report["acceptance"].update(
        {
            "eligible_candidate_fingerprints": [],
            "research_value_candidate_fingerprints": [],
            "uniform_frontier_status": "failed",
            "dynamic_baseline_status": "failed",
            "calibrated_baseline_status": "failed",
            "highest_risk_assumption_status": "failed",
            "failure_reason": "no hard-gate-valid joint candidate dominated a uniform-4 comparator",
        }
    )
    components = report["provenance"]["evaluation_identity_components"]
    components["same_runtime_uniform4"] = report["same_runtime_uniform4"]
    report["provenance"]["evaluation_identity"] = hashlib.sha256(
        canonical_json_bytes(components)
    ).hexdigest()

    validate_tier1_joint_report(report)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda report: report["candidates"][0]["prune_transform"].update(
                {"output_block_count": 12}
            ),
            "physical prune receipt",
        ),
        (
            lambda report: report["candidates"][0].update(
                {"matches_or_beats_dynamic_baseline": False}
            ),
            "dynamic-baseline claim",
        ),
        (
            lambda report: report["candidates"][0]["runtime"]["decode"].update(
                {"priority_class": "default"}
            ),
            "process priority",
        ),
        (
            lambda report: report["candidates"][0]["runtime"]["decode"].update(
                {"decode_repetitions": 11}
            ),
            "100-repetition steady-state",
        ),
        (
            lambda report: report["candidates"][0]["runtime"]["decode"].update(
                {"cpu_affinity": [0, 1, 2, 3, 4, 5]}
            ),
            "CPU affinity drifted",
        ),
        (
            lambda report: report["candidates"][0]["runtime"]["decode"][
                "load_guard"
            ].update({"max_background_cpu_percent": 99.0}),
            "clean-load threshold drifted",
        ),
        (
            lambda report: report["provenance"].update(
                {"git_commit": "not-a-commit"}
            ),
            "evidence Git commit is invalid",
        ),
        (
            lambda report: report["candidates"][0]["perplexity"].update(
                {"perplexity_ratio": 99.0}
            ),
            "rounded tool output",
        ),
        (
            lambda report: report["provenance"]["evaluation_identity_components"].pop(
                "structural_search_report"
            ),
            "structural search report is absent from evaluator identity",
        ),
    ],
)
def test_joint_report_fails_closed_on_semantic_corruption(mutate, message: str) -> None:
    report = _report()
    mutate(report)
    if "absent from evaluator identity" in message:
        report["provenance"]["evaluation_identity"] = hashlib.sha256(
            canonical_json_bytes(report["provenance"]["evaluation_identity_components"])
        ).hexdigest()

    with pytest.raises(ValueError, match=message):
        validate_tier1_joint_report(report)
