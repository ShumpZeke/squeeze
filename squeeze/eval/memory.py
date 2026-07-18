from __future__ import annotations

from collections.abc import Callable
import threading

import psutil


def current_process_tree_memory() -> tuple[int, int]:
    root = psutil.Process()
    try:
        processes = [root, *root.children(recursive=True)]
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        processes = [root]

    rss_total = 0
    private_total = 0
    for process in processes:
        try:
            reading = process.memory_info()
            rss_total += int(reading.rss)
            private_total += int(reading.private)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return rss_total, private_total


def current_process_tree_rss() -> int:
    return current_process_tree_memory()[0]


def current_process_tree_private() -> int:
    return current_process_tree_memory()[1]


def current_process_tree_native_peaks() -> tuple[int, int]:
    root = psutil.Process()
    try:
        processes = [root, *root.children(recursive=True)]
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        processes = [root]

    peak_working_set_total = 0
    peak_private_commit_total = 0
    for process in processes:
        try:
            reading = process.memory_info()
            peak_working_set_total += int(reading.peak_wset)
            peak_private_commit_total += int(reading.peak_pagefile)
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return peak_working_set_total, peak_private_commit_total


def capture_memory_checkpoint(
    *,
    read_current: Callable[[], tuple[int, int]] = current_process_tree_memory,
    read_peaks: Callable[[], tuple[int, int]] = current_process_tree_native_peaks,
) -> dict[str, int]:
    working_set_bytes, private_bytes = read_current()
    peak_working_set_bytes, peak_private_bytes = read_peaks()
    return {
        "working_set_bytes": int(working_set_bytes),
        "private_bytes": int(private_bytes),
        "peak_working_set_bytes": int(peak_working_set_bytes),
        "peak_private_bytes": int(peak_private_bytes),
    }


class PeakRssSampler:
    def __init__(
        self,
        *,
        read_rss: Callable[[], int | tuple[int, int]] = current_process_tree_rss,
        interval_seconds: float = 0.02,
    ):
        if interval_seconds <= 0:
            raise ValueError("RSS sampling interval must be positive")
        self._read_rss = read_rss
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._lock = threading.Lock()
        self.peak_bytes = 0
        self.peak_secondary_bytes = 0

    def sample_once(self) -> None:
        raw_reading = self._read_rss()
        if isinstance(raw_reading, tuple):
            reading, secondary = (int(value) for value in raw_reading)
        else:
            reading = int(raw_reading)
            secondary = 0
        if reading < 0 or secondary < 0:
            raise ValueError("RSS reading cannot be negative")
        with self._lock:
            self.peak_bytes = max(self.peak_bytes, reading)
            self.peak_secondary_bytes = max(self.peak_secondary_bytes, secondary)

    def start(self) -> "PeakRssSampler":
        if self._thread is not None:
            raise RuntimeError("RSS sampler is already running")
        self.sample_once()
        self._thread = threading.Thread(target=self._sample_loop, name="squeeze-peak-rss", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join()
        self._thread = None
        if self._error is not None:
            raise RuntimeError("Peak-RSS sampling failed") from self._error
        self.sample_once()

    def _sample_loop(self) -> None:
        try:
            while not self._stop_event.wait(self._interval_seconds):
                self.sample_once()
        except BaseException as exc:
            self._error = exc
            self._stop_event.set()

    def __enter__(self) -> "PeakRssSampler":
        return self.start()

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()
