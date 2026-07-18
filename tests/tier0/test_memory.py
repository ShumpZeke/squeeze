from types import SimpleNamespace

import squeeze.eval.memory as memory_module
from squeeze.eval.memory import (
    PeakRssSampler,
    capture_memory_checkpoint,
    current_process_tree_native_peaks,
    current_process_tree_private,
)


def test_peak_sampler_keeps_high_water_mark() -> None:
    readings = iter((100, 300, 200))
    sampler = PeakRssSampler(read_rss=lambda: next(readings), interval_seconds=1.0)

    sampler.sample_once()
    sampler.sample_once()
    sampler.sample_once()

    assert sampler.peak_bytes == 300


def test_peak_sampler_tracks_two_counters_in_one_read() -> None:
    readings = iter(((100, 1_000), (300, 900), (200, 1_100)))
    sampler = PeakRssSampler(read_rss=lambda: next(readings), interval_seconds=1.0)

    sampler.sample_once()
    sampler.sample_once()
    sampler.sample_once()

    assert sampler.peak_bytes == 300
    assert sampler.peak_secondary_bytes == 1_100


def test_private_memory_sums_root_and_children(monkeypatch) -> None:
    child = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=10, private=30))
    root = SimpleNamespace(
        children=lambda recursive: [child],
        memory_info=lambda: SimpleNamespace(rss=20, private=70),
    )
    monkeypatch.setattr(memory_module.psutil, "Process", lambda: root)

    assert current_process_tree_private() == 100


def test_native_peak_counters_sum_root_and_children(monkeypatch) -> None:
    child = SimpleNamespace(
        memory_info=lambda: SimpleNamespace(peak_wset=30, peak_pagefile=50)
    )
    root = SimpleNamespace(
        children=lambda recursive: [child],
        memory_info=lambda: SimpleNamespace(peak_wset=70, peak_pagefile=90),
    )
    monkeypatch.setattr(memory_module.psutil, "Process", lambda: root)

    assert current_process_tree_native_peaks() == (100, 140)


def test_memory_checkpoint_records_current_and_native_peak_counters() -> None:
    assert capture_memory_checkpoint(
        read_current=lambda: (100, 200),
        read_peaks=lambda: (300, 400),
    ) == {
        "working_set_bytes": 100,
        "private_bytes": 200,
        "peak_working_set_bytes": 300,
        "peak_private_bytes": 400,
    }
