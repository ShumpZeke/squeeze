from types import SimpleNamespace

import pytest

from squeeze.genome import Schedule
from squeeze.search.tier1 import INT4_128, INT4_256, build_schedule, pythia_weight_layout
from squeeze.verify.meta_optimizer import (
    validate_active_metrics,
    validate_replay_metrics,
    validate_scorer_predictions,
)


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

    report["selection"]["role_counts"] = {
        "exploit": 1,
        "uncertainty": 0,
        "novelty": 0,
    }
    report["evaluations"][0]["selection_role"] = "exploit"
    report["evaluations"][1]["selection_role"] = "matched-random"
    validate_active_metrics(
        report,
        config=config,
        historical_local_llm_fitness=0.9,
        prior_active_random_fitness=(0.95,),
    )
    report["selection"]["role_counts"]["exploit"] = 0
    report["selection"]["role_counts"]["novelty"] = 1
    with pytest.raises(ValueError, match="role counts"):
        validate_active_metrics(
            report,
            config=config,
            historical_local_llm_fitness=0.9,
            prior_active_random_fitness=(0.95,),
        )
    report["selection"]["role_counts"]["exploit"] = 1
    report["selection"]["role_counts"]["novelty"] = 0

    report["evaluations"][0]["metrics"]["fitness"] += 0.01
    with pytest.raises(ValueError, match="fitness"):
        validate_active_metrics(
            report,
            config=config,
            historical_local_llm_fitness=0.9,
            prior_active_random_fitness=(0.95,),
        )


def test_replay_validator_recomputes_samples_summaries_and_comparison() -> None:
    protocol = {
        "repeats_per_arm": 3,
        "source_fp16_bytes": 1000,
        "reference_tok_per_s": 100.0,
        "size_weight": 1.0,
        "speed_weight": 0.5,
        "kl_weight": 2.0,
    }

    def candidate(arm: str, speeds: tuple[float, ...]) -> dict:
        samples = []
        for repeat, speed in enumerate(speeds, start=1):
            fitness = 1.0 + 0.5 * __import__("math").log2(speed / 100.0) - 0.2
            samples.append(
                {
                    "repeat": repeat,
                    "artifact_bytes": 500,
                    "kl_divergence": 0.1,
                    "tok_per_s": speed,
                    "fitness": fitness,
                }
            )
        fitness = [sample["fitness"] for sample in samples]
        return {
            "arm": arm,
            "artifact_bytes": 500,
            "samples": samples,
            "summary": {
                "median_fitness": sorted(fitness)[1],
                "min_fitness": min(fitness),
                "max_fitness": max(fitness),
                "median_tok_per_s": sorted(speeds)[1],
                "min_tok_per_s": min(speeds),
                "max_tok_per_s": max(speeds),
                "median_kl_divergence": 0.1,
            },
        }

    report = {
        "protocol": protocol,
        "candidates": [
            candidate("learned", (130.0, 140.0, 150.0)),
            candidate("matched-random", (100.0, 110.0, 120.0)),
        ],
    }
    from squeeze.meta_optimizer.replay import summarize_replay

    report["comparison"] = summarize_replay(
        learned_fitness=tuple(
            sample["fitness"] for sample in report["candidates"][0]["samples"]
        ),
        matched_random_fitness=tuple(
            sample["fitness"] for sample in report["candidates"][1]["samples"]
        ),
    )
    report["status"] = report["comparison"]["status"]

    result = validate_replay_metrics(report)
    assert result["accepted"] is True

    report["candidates"][0]["samples"][0]["fitness"] += 0.01
    with pytest.raises(ValueError, match="sample fitness"):
        validate_replay_metrics(report)


def test_scorer_prediction_validator_recomputes_recorded_scores() -> None:
    learned = _evaluation("learned", 1.2)
    random = _evaluation("matched-random", 1.0)
    learned.update({"predicted_fitness": 0.8, "predicted_uncertainty": 0.1})
    random.update({"predicted_fitness": 0.4, "predicted_uncertainty": 0.2})

    class StaticScorer:
        def score_many(self, action_tokens):
            assert len(action_tokens) == 2
            return ((0.8, 0.1), (0.4, 0.2))

    report = {"evaluations": [learned, random]}
    validate_scorer_predictions(report, StaticScorer())

    learned["predicted_fitness"] = 0.7
    with pytest.raises(ValueError, match="predicted fitness"):
        validate_scorer_predictions(report, StaticScorer())
