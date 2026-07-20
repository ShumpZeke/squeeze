import pytest

from squeeze.meta_optimizer.active import compare_active_results, rank_active_parents
from squeeze.meta_optimizer.replay import summarize_replay
from squeeze.search.tier1 import INT4_128, INT4_256, INT8, build_schedule, pythia_weight_layout


def test_active_comparison_requires_strict_win_over_both_baselines() -> None:
    comparison = compare_active_results(
        learned_fitness=(1.2, 0.9),
        matched_random_fitness=(1.0, 0.8),
        historical_local_llm_fitness=1.1,
        prior_active_random_fitness=(1.05,),
    )
    assert comparison["accepted"] is True
    assert comparison["status"] == "learned-beats-baselines"
    assert comparison["learned_best_fitness"] == pytest.approx(1.2)
    assert comparison["strongest_baseline_fitness"] == pytest.approx(1.1)

    tied = compare_active_results(
        learned_fitness=(1.1,),
        matched_random_fitness=(1.0,),
        historical_local_llm_fitness=1.1,
        prior_active_random_fitness=(1.1,),
    )
    assert tied["accepted"] is False
    assert tied["status"] == "bootstrap-no-strict-win"


@pytest.mark.parametrize("values", [(), (float("nan"),), (float("inf"),)])
def test_active_comparison_rejects_missing_or_nonfinite_values(values) -> None:
    with pytest.raises(ValueError):
        compare_active_results(
            learned_fitness=values,
            matched_random_fitness=(1.0,),
            historical_local_llm_fitness=1.0,
            prior_active_random_fitness=(),
        )


def test_replay_summary_uses_strict_median_comparison() -> None:
    result = summarize_replay(
        learned_fitness=(0.90, 0.94, 0.96, 0.93, 0.95),
        matched_random_fitness=(0.91, 0.92, 0.90, 0.93, 0.89),
    )

    assert result["accepted"] is True
    assert result["status"] == "learned-median-beats-matched-random"
    assert result["learned_median_fitness"] == pytest.approx(0.94)
    assert result["matched_random_median_fitness"] == pytest.approx(0.91)
    assert result["median_margin"] == pytest.approx(0.03)
    assert result["learned_pairwise_win_rate"] == pytest.approx(20 / 25)

    tied = summarize_replay(
        learned_fitness=(0.9, 1.0, 1.1),
        matched_random_fitness=(0.8, 1.0, 1.2),
    )
    assert tied["accepted"] is False
    assert tied["status"] == "no-strict-median-win"


@pytest.mark.parametrize(
    ("learned", "matched_random"),
    [
        ((), (1.0,)),
        ((1.0,), ()),
        ((float("nan"),), (1.0,)),
        ((1.0,), (float("inf"),)),
    ],
)
def test_replay_summary_rejects_missing_or_nonfinite_values(
    learned: tuple[float, ...], matched_random: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        summarize_replay(
            learned_fitness=learned,
            matched_random_fitness=matched_random,
        )


def test_active_parent_ranking_includes_prior_round_winners() -> None:
    paths = sorted(pythia_weight_layout())

    def schedule(first):
        assignments = {path: INT4_256 for path in paths}
        assignments[paths[0]] = first
        return build_schedule(assignments)

    source_low = schedule(INT4_128)
    source_mid = schedule(INT8)
    prior_best_assignments = {path: INT4_128 for path in paths}
    prior_best_assignments[paths[0]] = INT8
    prior_best = build_schedule(prior_best_assignments)

    def evaluation(candidate, fitness):
        return {
            "schedule": candidate.canonical_dict(),
            "schedule_fingerprint": candidate.fingerprint(),
            "metrics": {"fitness": fitness},
        }

    ranked = rank_active_parents(
        source_evaluations=(
            evaluation(source_low, 0.80),
            evaluation(source_mid, 0.90),
        ),
        prior_reports=(
            {"evaluations": [evaluation(prior_best, 0.98)]},
        ),
        count=2,
    )

    assert [item["schedule_fingerprint"] for item in ranked] == [
        prior_best.fingerprint(),
        source_mid.fingerprint(),
    ]
