from copy import deepcopy
import hashlib

import pytest

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.search.tier1_gguf import GGUFSchedule, compute_candidate_fitness
from squeeze.search.tier1_gguf_report import validate_tier1_gguf_report


SHA = "a" * 64


def _receipt(path: str, size: int) -> dict:
    return {"path": path, "bytes": size, "sha256": SHA}


def _load_guard() -> dict:
    return {
        "accepted": True,
        "max_background_cpu_percent": 10.0,
        "samples_required": 3,
        "sample_interval_seconds": 1.0,
        "wait_timeout_seconds": 120.0,
        "observed_samples_percent": [4.0, 3.0, 2.0],
        "accepted_window_percent": [4.0, 3.0, 2.0],
        "waited_seconds": 3.0,
        "cooldown_seconds": 30.0,
    }


def _report() -> dict:
    schedule = GGUFSchedule("Q5_K_M", "q8_0", 0, "q8_0")
    fingerprint = schedule.fingerprint()
    perplexity = {
        "perplexity": 95.919484,
        "reference_perplexity": 90.636109,
        "perplexity_ratio": 1.058292,
        "perplexity_degradation_percent": 5.8292,
        "kl_divergence": 0.055342,
        "maximum_kl_divergence": 0.641728,
        "same_top_probability_percent": 83.088,
        "peak_process_tree_ram_bytes": 700_000_000,
        "elapsed_seconds": 8.0,
        "stdout_sha256": SHA,
        "stderr_sha256": SHA,
    }
    runtime = {
        "accepted": True,
        "engine": "llama.cpp",
        "release": "b10066",
        "decode": {
            "decode_tok_per_s": 348.7,
            "decode_tokens": 128,
            "peak_process_tree_ram_bytes": 800_000_000,
            "elapsed_seconds": 2.0,
            "stdout_sha256": SHA,
            "stderr_sha256": SHA,
            "load_guard": _load_guard(),
            "cpu_affinity": [0, 2, 4, 6, 8, 10],
            "priority_class": "high",
        },
        "peak_process_tree_ram_bytes": 800_000_000,
    }
    fitness = compute_candidate_fitness(
        source_bytes=326_665_632,
        artifact_bytes=133_659_584,
        candidate_tok_per_s=348.7,
        reference_tok_per_s=250.0,
        kl_divergence=perplexity["kl_divergence"],
        candidate_perplexity=perplexity["perplexity"],
        reference_perplexity=perplexity["reference_perplexity"],
        peak_ram_bytes=runtime["peak_process_tree_ram_bytes"],
        max_peak_ram_bytes=8_589_934_592,
        runtime_valid=True,
    )
    candidate = {
        "schedule": schedule.canonical_dict(),
        "schedule_fingerprint": fingerprint,
        "artifact": _receipt("artifacts/candidate.gguf", 133_659_584),
        "quantization": {
            "manual_override_count": 4,
            "protected_block_marker": "blk.0.",
            "stdout_sha256": SHA,
            "stderr_sha256": SHA,
            "elapsed_seconds": 2.0,
        },
        "perplexity": perplexity,
        "runtime": runtime,
        "full_fitness": fitness,
        "dominates_same_runtime_uniform4": ["Q4_0", "Q4_K_M"],
    }
    identity_components = {"probe": _receipt("probe.txt", 100)}
    report = {
        "schema_version": 2,
        "milestone": "M6-tier1-gguf-rescue-search",
        "status": "accepted",
        "model": {
            "id": "EleutherAI/pythia-160m",
            "revision": "revision",
            "block_count": 1,
            "target_runtime": "llama.cpp-cpu",
        },
        "provenance": {
            "config_snapshot": {},
            "evaluation_identity": hashlib.sha256(
                canonical_json_bytes(identity_components)
            ).hexdigest(),
            "evaluation_identity_components": identity_components,
            "git_commit": "commit",
            "seed": 1,
        },
        "toolchain": {
            "release": "b10066",
            "commit": "commit",
            "receipts": {
                name: _receipt(f"tools/{name}", 100)
                for name in (
                    "binary_archive",
                    "source_archive",
                    "quantizer",
                    "perplexity",
                    "bench",
                )
            },
        },
        "reference": {
            "source_fp16": _receipt("source.gguf", 326_665_632),
            "probe": _receipt("probe.txt", 100),
            "base_logits": _receipt("logits.bin", 1000),
            "fp16_decode": {
                "decode_tok_per_s": 250.0,
                "decode_tokens": 128,
                "peak_process_tree_ram_bytes": 900_000_000,
                "load_guard": _load_guard(),
                "cpu_affinity": [0, 2, 4, 6, 8, 10],
                "priority_class": "high",
            },
        },
        "same_runtime_uniform4": {
            "protocol": "identical-llama.cpp-toolchain-probe-logits-and-runtime",
            "comparators": [
                {
                    "variant_id": variant,
                    "artifact": _receipt(f"artifacts/{variant}.gguf", size),
                    "quantization": {
                        "quant_type": variant,
                        "manual_override_count": 0,
                    },
                    "perplexity": {
                        "perplexity": 200.0,
                        "kl_divergence": kl,
                    },
                    "runtime": {
                        "accepted": True,
                        "engine": "llama.cpp",
                        "decode": {
                            "decode_tok_per_s": 300.0,
                            "load_guard": _load_guard(),
                            "cpu_affinity": [0, 2, 4, 6, 8, 10],
                            "priority_class": "high",
                        },
                    },
                }
                for variant, size, kl in (
                    ("Q4_0", 221_066_113, 2.01126698777),
                    ("Q4_K_M", 230_000_000, 1.5),
                )
            ],
        },
        "historical_cross_runtime_uniform_int4": {
            "baseline_report": _receipt("reports/baselines.json", 1000),
            "artifact_bytes": 221_066_113,
            "kl_divergence": 2.01126698777,
            "perplexity": 362.0,
            "excluded_from_acceptance": True,
            "reason": "historical only",
        },
        "search": {
            "method": "exhaustive-single-protected-block",
            "candidate_count": 1,
            "structural_evidence": _receipt("reports/tier1.json", 1000),
        },
        "candidates": [candidate],
        "champion": {
            "schedule_fingerprint": fingerprint,
            "protected_block": 0,
            "artifact": candidate["artifact"],
            "perplexity": perplexity,
            "runtime": runtime,
            "full_fitness": fitness,
        },
        "acceptance": {
            "eligible_candidate_fingerprints": [fingerprint],
            "non_uniform": True,
            "dominates_same_runtime_uniform4": True,
            "perplexity_hard_gate_percent": 10.0,
            "peak_ram_budget_bytes": 8_589_934_592,
            "failure_reason": None,
        },
    }
    return report


def test_gguf_report_recomputes_acceptance_and_champion() -> None:
    validate_tier1_gguf_report(_report())


def test_gguf_report_preserves_valid_gate_failure_without_a_champion() -> None:
    report = _report()
    report["same_runtime_uniform4"]["comparators"][0]["artifact"]["bytes"] = 100
    report["same_runtime_uniform4"]["comparators"][1]["artifact"]["bytes"] = 101
    report["candidates"][0]["dominates_same_runtime_uniform4"] = []
    report["status"] = "gate-failed"
    report["champion"] = None
    report["acceptance"].update(
        {
            "eligible_candidate_fingerprints": [],
            "non_uniform": False,
            "dominates_same_runtime_uniform4": False,
            "failure_reason": "no fair dominator",
        }
    )

    validate_tier1_gguf_report(report)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda report: report["candidates"][0]["schedule"].update(
                {"protected_block": 1}
            ),
            "fingerprint",
        ),
        (
            lambda report: report["candidates"][0]["full_fitness"].update(
                {"hard_rejected": True}
            ),
            "hard-rejection status",
        ),
        (
            lambda report: report["candidates"][0].update(
                {"dominates_same_runtime_uniform4": []}
            ),
            "same-runtime dominance claim",
        ),
        (
            lambda report: report["acceptance"].update(
                {"eligible_candidate_fingerprints": []}
            ),
            "eligible candidate set",
        ),
        (
            lambda report: report["candidates"][0]["runtime"]["decode"][
                "load_guard"
            ].update({"cooldown_seconds": 0.0}),
            "cooldown is too short",
        ),
        (
            lambda report: report["candidates"][0]["runtime"]["decode"].update(
                {"priority_class": "default"}
            ),
            "process priority",
        ),
    ],
)
def test_gguf_report_fails_closed_on_semantic_corruption(mutate, message: str) -> None:
    report = deepcopy(_report())
    mutate(report)

    with pytest.raises(ValueError, match=message):
        validate_tier1_gguf_report(report)
