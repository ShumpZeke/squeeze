import math
import statistics

import pytest

from squeeze.meta_optimizer.outer import compare_outer_results
from squeeze.verify.meta_optimizer_outer import validate_outer_metrics


def _candidate(role: str, speeds: tuple[float, ...], *, reference_speed: float) -> dict:
    samples = []
    for repeat, speed in enumerate(speeds, start=1):
        kl = 0.1
        fitness = math.log2(1000 / 500) + 0.5 * math.log2(speed / reference_speed) - 2 * kl
        samples.append(
            {
                "repeat": repeat,
                "order_index": repeat - 1,
                "artifact_bytes": 500,
                "kl_divergence": kl,
                "tok_per_s": speed,
                "fitness": fitness,
            }
        )
    fitness = [sample["fitness"] for sample in samples]
    return {
        "role": role,
        "artifact": {"total_bytes": 500},
        "samples": samples,
        "summary": {
            "median_fitness": statistics.median(fitness),
            "min_fitness": min(fitness),
            "max_fitness": max(fitness),
            "median_tok_per_s": statistics.median(speeds),
            "min_tok_per_s": min(speeds),
            "max_tok_per_s": max(speeds),
            "median_kl_divergence": kl,
        },
    }


def _revision(label: str) -> dict:
    reference_speed = 100.0
    reference_samples = [
        {"repeat": repeat, "order_index": repeat - 1, "kl_divergence": 0.0, "tok_per_s": speed}
        for repeat, speed in enumerate((95.0, 100.0, 105.0), start=1)
    ]
    return {
        "label": label,
        "source_fp16": {"bytes": 1000},
        "reference": {
            "samples": reference_samples,
            "median_tok_per_s": reference_speed,
            "median_kl_divergence": 0.0,
        },
        "candidates": [
            _candidate("learned", (130.0, 140.0, 150.0), reference_speed=reference_speed),
            _candidate("matched-random", (110.0, 120.0, 125.0), reference_speed=reference_speed),
            _candidate("local-llm", (100.0, 105.0, 110.0), reference_speed=reference_speed),
        ],
    }


def test_outer_validator_recomputes_every_sample_summary_and_revision() -> None:
    revisions = [_revision("step50000"), _revision("step100000")]
    report = {
        "status": "outer-transfer-proven",
        "protocol": {
            "repeats_per_role": 3,
            "size_weight": 1.0,
            "speed_weight": 0.5,
            "kl_weight": 2.0,
        },
        "revisions": revisions,
    }
    report["comparison"] = compare_outer_results(revisions)

    result = validate_outer_metrics(report)

    assert result["accepted"] is True
    assert result["revisions_won"] == 2

    report["revisions"][0]["candidates"][0]["samples"][0]["fitness"] += 0.01
    with pytest.raises(ValueError, match="sample fitness"):
        validate_outer_metrics(report)
