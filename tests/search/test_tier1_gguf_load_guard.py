from collections.abc import Iterator

import pytest

from squeeze.search.tier1_gguf_pipeline import wait_for_clean_cpu


def _sampler(values: list[float]):
    iterator: Iterator[float] = iter(values)

    def sample(*, interval: float) -> float:
        assert interval == 1.0
        return next(iterator)

    return sample


def _clock(values: list[float]):
    iterator: Iterator[float] = iter(values)
    return lambda: next(iterator)


def test_clean_cpu_guard_requires_consecutive_clean_samples() -> None:
    receipt = wait_for_clean_cpu(
        max_percent=10.0,
        samples_required=3,
        interval_seconds=1.0,
        timeout_seconds=20.0,
        sample_cpu=_sampler([5.0, 20.0, 4.0, 3.0, 2.0]),
        clock=_clock([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
    )

    assert receipt["accepted_window_percent"] == [4.0, 3.0, 2.0]
    assert receipt["observed_samples_percent"] == [5.0, 20.0, 4.0, 3.0, 2.0]


def test_clean_cpu_guard_refuses_persistently_dirty_load() -> None:
    with pytest.raises(RuntimeError, match="measurement refused"):
        wait_for_clean_cpu(
            max_percent=10.0,
            samples_required=3,
            interval_seconds=1.0,
            timeout_seconds=3.0,
            sample_cpu=_sampler([50.0, 40.0, 30.0]),
            clock=_clock([0.0, 1.0, 2.0, 3.0]),
        )
