from types import SimpleNamespace

import pytest

from squeeze.genome import Schedule
from squeeze.search.tier1 import INT4_128, INT4_256, build_schedule, pythia_weight_layout
from squeeze.verify.meta_optimizer import validate_active_metrics


def _evaluation(arm: str, fitness: float) -> dict:
    spec = INT4_256 if arm == "learned" else INT4_128
    schedule = build_schedule({path: spec for path in pythia_weight_layout()})
    source_bytes = 1000
    artifact_bytes = 500
    kl = 0.1
    reference_speed = 100.0
    speed_weight = 0.5
    size_weight = 1.0
    kl_weight = 2.0
    import math

    speed = reference_speed * 2 ** (
        (fitness - size_weight * math.log2(source_bytes / artifact_bytes) + kl_weight * kl)
        / speed_weight
    )
    return {
        "arm": arm,
        "schedule": schedule.canonical_dict(),
        "schedule_fingerprint": schedule.fingerprint(),
        "metrics": {
            "artifact_bytes": artifact_bytes,
            "kl_divergence": kl,
            "tok_per_s": speed,
            "fitness": fitness,
        },
    }


def test_metric_validator_recomputes_fitness_and_strict_comparison() -> None:
    report = {
        "selection": {"learned_budget": 1, "matched_random_budget": 1},
        "reference": {"source_fp16": {"bytes": 1000}, "reference_tok_per_s": 100.0},
        "evaluations": [_evaluation("learned", 1.2), _evaluation("matched-random", 1.0)],
        "comparison": {
            "accepted": True,
            "status": "learned-beats-baselines",
            "learned_best_fitness": 1.2,
            "matched_random_best_fitness": 1.0,
            "historical_local_llm_best_fitness": 0.9,
            "prior_active_random_best_fitness": 0.95,
            "strongest_baseline_fitness": 1.0,
            "learned_minus_random": 0.2,
            "learned_minus_local_llm": 0.3,
        },
        "status": "learned-beats-baselines",
    }
    config = SimpleNamespace(size_weight=1.0, speed_weight=0.5, kl_weight=2.0)

    result = validate_active_metrics(
        report,
        config=config,
        historical_local_llm_fitness=0.9,
        prior_active_random_fitness=(0.95,),
    )
    assert result["accepted"] is True

    report["evaluations"][0]["metrics"]["fitness"] += 0.01
    with pytest.raises(ValueError, match="fitness"):
        validate_active_metrics(
            report,
            config=config,
            historical_local_llm_fitness=0.9,
            prior_active_random_fitness=(0.95,),
        )
