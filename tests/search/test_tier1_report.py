from copy import deepcopy
import hashlib
import json
import math

import pytest

from squeeze.search.tier1 import full_fitness
from squeeze.search.tier1_report import validate_tier1_report


def _evaluation(name: str, *, size: int, kl: float, mixed: bool) -> dict[str, object]:
    fitness = math.log2(400 / size) + 0.5 * math.log2(100 / 100) - 2 * kl
    specs = {"a": "int4-block256", "b": "int8-dynamic" if mixed else "int4-block256"}
    return {
        "schedule": {"schema_version": 1},
        "schedule_fingerprint": name * 64,
        "arm": "seed",
        "parent_fingerprint": None,
        "metrics": {
            "artifact_bytes": size,
            "kl_divergence": kl,
            "tok_per_s": 100.0,
            "fitness": fitness,
        },
        "artifact": {
            "files": [{"path": f"artifacts/{name}.onnx", "bytes": size, "sha256": name * 64}],
            "total_bytes": size,
        },
        "artifact_manifest": {"path": f"manifests/{name}.json", "sha256": name * 64},
        "capability_audit": {
            "accepted": True,
            "dense_fallback_credit": False,
            "scheduled_counts": {
                "int4-block128": 0,
                "int4-block256": 48 if mixed else 49,
                "int8": 1 if mixed else 0,
            },
        },
        "node_specs": specs,
    }


def _report() -> dict[str, object]:
    baseline = _evaluation("a", size=200, kl=0.5, mixed=False)
    winner = _evaluation("b", size=190, kl=0.4, mixed=True)
    stage2_fitness = full_fitness(
        source_bytes=400,
        artifact_bytes=190,
        candidate_tok_per_s=105.0,
        reference_tok_per_s=100.0,
        kl_divergence=0.4,
        candidate_perplexity=2.1,
        reference_perplexity=2.0,
        peak_ram_bytes=200,
        max_peak_ram_bytes=8_000,
        runtime_valid=True,
    )
    stage2 = {
        "schedule_fingerprint": "b" * 64,
        "metrics": {
            "perplexity": 2.1,
            "kl_divergence": 0.4,
            "tok_per_s": 105.0,
            "peak_ram_bytes": 200,
        },
        "runtime": {
            "accepted": True,
            "providers": ["CPUExecutionProvider"],
            "inputs": 26,
            "outputs": 25,
            "zero_length_past_validated": True,
        },
        "full_fitness": {
            "fitness": stage2_fitness.fitness,
            "size_term": stage2_fitness.size_term,
            "speed_term": stage2_fitness.speed_term,
            "kl_term": stage2_fitness.kl_term,
            "perplexity_penalty": stage2_fitness.perplexity_penalty,
            "perplexity_degradation_percent": stage2_fitness.perplexity_degradation_percent,
            "hard_rejected": False,
            "rejection_reasons": [],
        },
    }
    report = {
        "schema_version": 1,
        "milestone": "M6-tier1-whole-model-search",
        "provenance": {
            "config_snapshot": {
                "smoke_mode": False,
                "stage2_frontier_candidates": 1,
                "max_perplexity_degradation_percent": 10.0,
                "max_peak_ram_bytes": 8_000,
                "heldout_interval": 10,
            },
            "git_commit": "abcdef0",
            "lockfile_sha256": "c" * 64,
            "probe_sha256": "d" * 64,
            "seed": 1729,
        },
        "evaluation_identity": "f" * 64,
        "reference": {
            "source_fp16": {"bytes": 400},
            "stage1_fp32_target_cpu": {
                "kl_divergence": 0.0,
                "tok_per_s": 100.0,
                "cache": {
                    "path": "artifacts/reference-speed.json",
                    "bytes": 10,
                    "sha256": "9" * 64,
                    "identity": {"probe": "fixed"},
                },
            },
            "stage2_fp32": {
                "baseline_report": {
                    "path": "reports/baselines.json",
                    "bytes": 123,
                    "sha256": "8" * 64,
                },
                "metrics": {
                    "perplexity": 2.0,
                    "kl_divergence": 0.0,
                    "tok_per_s": 100.0,
                    "peak_ram_bytes": 300,
                },
            },
            "committed_uniform_int4": {
                "artifact_bytes": 200,
                "kl_divergence": 0.5,
            },
        },
        "local_llm": {
            "model": "tiny-local",
            "proposal_stats": {
                "api_calls": 10,
                "accepted_changes": 10,
                "noop_responses": 0,
                "repaired_noops": 0,
            },
        },
        "stage1_provider_audit": {
            "accepted": True,
            "configured_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "provider_event_counts": {"CUDAExecutionProvider": 100},
            "scheduled_operator_counts": {"CUDAExecutionProvider:MatMulNBits": 49},
            "scheduled_operator_total": 49,
            "cuda_quantized_operator_count": 49,
        },
        "search": {
            "generation": 10,
            "resume_count": 1,
            "candidate_count": 2,
            "islands": 2,
            "archive": {"cells": [{"key": [1, 1]}, {"key": [2, 2]}]},
            "arm_stats": {
                "random": {"proposals": 10, "wins": 1},
                "local-llm": {"proposals": 10, "wins": 2},
            },
            "heldout_checks": [
                {"generation": 10, "fitness_probe_kl": 0.4, "heldout_probe_kl": 0.41, "passed": True}
            ],
            "checkpoint": {"path": "checkpoints/tier1.json", "bytes": 10, "sha256": "e" * 64},
        },
        "evaluations": [baseline, winner],
        "stage1_champion": {"schedule_fingerprint": "b" * 64, "metrics": winner["metrics"]},
        "champion": {
            "schedule_fingerprint": "b" * 64,
            "stage1_metrics": winner["metrics"],
            "stage2_metrics": stage2["metrics"],
            "full_fitness": stage2["full_fitness"],
        },
        "uniform_int4_comparison": {
            "baseline_artifact_bytes": 200,
            "baseline_kl_divergence": 0.5,
            "baseline_report_sha256": "8" * 64,
            "dominating_schedule_fingerprints": ["b" * 64],
        },
        "stage2_frontier": [stage2],
        "stage2_archive": [
            {"schedule_fingerprint": "a" * 64, "validation_status": "provisional"},
            {"schedule_fingerprint": "b" * 64, "validation_status": "accepted"},
        ],
    }
    components = {
        "committed_baseline_report": report["reference"]["stage2_fp32"]["baseline_report"],
        "fixed_test_identity": "tier1",
    }
    report["evaluation_identity_components"] = components
    report["evaluation_identity"] = hashlib.sha256(
        json.dumps(components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return report


def test_tier1_report_accepts_measured_dominance_and_both_arms() -> None:
    validate_tier1_report(_report())


def test_tier1_report_rejects_missing_arm_or_false_dominance() -> None:
    missing_arm = deepcopy(_report())
    missing_arm["search"]["arm_stats"]["local-llm"]["proposals"] = 0
    with pytest.raises(ValueError, match="mutation arm"):
        validate_tier1_report(missing_arm)

    false = deepcopy(_report())
    false["evaluations"][1]["metrics"]["artifact_bytes"] = 201
    false["evaluations"][1]["artifact"]["total_bytes"] = 201
    false["evaluations"][1]["artifact"]["files"][0]["bytes"] = 201
    false["evaluations"][1]["metrics"]["fitness"] = math.log2(400 / 201) - 0.8
    false["stage1_champion"]["metrics"] = false["evaluations"][1]["metrics"]
    false["champion"]["stage1_metrics"] = false["evaluations"][1]["metrics"]
    with pytest.raises(ValueError, match="dominance"):
        validate_tier1_report(false)


def test_tier1_report_rejects_cpu_only_stage1_claim() -> None:
    report = deepcopy(_report())
    report["stage1_provider_audit"]["configured_providers"] = ["CPUExecutionProvider"]

    with pytest.raises(ValueError, match="CUDA provider"):
        validate_tier1_report(report)


def test_tier1_report_rejects_stage2_hard_failure_or_invalid_metrics() -> None:
    over_ppl = deepcopy(_report())
    over_ppl["stage2_frontier"][0]["metrics"]["perplexity"] = 2.21
    with pytest.raises(ValueError, match="full fitness"):
        validate_tier1_report(over_ppl)

    invalid_runtime = deepcopy(_report())
    invalid_runtime["stage2_frontier"][0]["runtime"]["accepted"] = False
    with pytest.raises(ValueError, match="full fitness"):
        validate_tier1_report(invalid_runtime)

    invalid_ram = deepcopy(_report())
    invalid_ram["stage2_frontier"][0]["metrics"]["peak_ram_bytes"] = -1
    with pytest.raises(ValueError, match="Stage 2 metric"):
        validate_tier1_report(invalid_ram)


def test_tier1_report_rejects_unbound_or_false_baseline() -> None:
    report = deepcopy(_report())
    report["uniform_int4_comparison"]["baseline_report_sha256"] = "7" * 64
    with pytest.raises(ValueError, match="baseline identity"):
        validate_tier1_report(report)

    report = deepcopy(_report())
    report["uniform_int4_comparison"]["baseline_artifact_bytes"] = 999
    with pytest.raises(ValueError, match="committed baseline"):
        validate_tier1_report(report)

    report = deepcopy(_report())
    report["evaluation_identity_components"]["committed_baseline_report"]["sha256"] = "6" * 64
    with pytest.raises(ValueError, match="evaluator identity"):
        validate_tier1_report(report)
