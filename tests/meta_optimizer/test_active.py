import pytest

from squeeze.meta_optimizer.active import compare_active_results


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
