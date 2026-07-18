from pathlib import Path
import sys

import pytest

from squeeze.search.checkpoint import load_checkpoint, write_checkpoint_atomic
from squeeze.watchdog import WatchdogDecision, decide_watchdog_action, run_with_watchdog


def test_checkpoint_write_is_atomic_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "tier1.json"
    payload = {"schema_version": 1, "generation": 2, "population": ["a", "b"]}

    write_checkpoint_atomic(path, payload)

    assert load_checkpoint(path) == payload
    assert list(tmp_path.glob("*.tmp")) == []


def test_checkpoint_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "tier1.json"
    path.write_text("not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(path)


def test_watchdog_parks_after_three_stale_restarts() -> None:
    assert decide_watchdog_action(age_seconds=1799, restart_count=0) == WatchdogDecision.WAIT
    assert decide_watchdog_action(age_seconds=1801, restart_count=0) == WatchdogDecision.RESTART
    assert decide_watchdog_action(age_seconds=1801, restart_count=2) == WatchdogDecision.RESTART
    assert decide_watchdog_action(age_seconds=1801, restart_count=3) == WatchdogDecision.PARK


def test_watchdog_kills_stale_process_and_writes_diagnostic(tmp_path: Path) -> None:
    event_log = tmp_path / "watchdog.jsonl"
    result = run_with_watchdog(
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        checkpoint_path=tmp_path / "missing-checkpoint.json",
        event_log_path=event_log,
        stale_after_seconds=0.05,
        maximum_restarts=0,
        poll_seconds=0.01,
    )

    assert result.status == "parked"
    assert result.restart_count == 0
    text = event_log.read_text(encoding="utf-8")
    assert '"event": "started"' in text
    assert '"event": "parked"' in text
    assert '"reason": "stale-checkpoint-restart-cap"' in text


def test_watchdog_restarts_crash_only_three_times_then_parks(tmp_path: Path) -> None:
    event_log = tmp_path / "crash-watchdog.jsonl"
    result = run_with_watchdog(
        command=[sys.executable, "-c", "raise SystemExit(7)"],
        checkpoint_path=tmp_path / "checkpoint.json",
        event_log_path=event_log,
        stale_after_seconds=30,
        maximum_restarts=3,
        poll_seconds=0.01,
    )

    assert result.status == "parked"
    assert result.returncode == 7
    assert result.restart_count == 3
    events = event_log.read_text(encoding="utf-8").splitlines()
    assert sum('"event": "started"' in line for line in events) == 1
    assert sum('"event": "restarted"' in line for line in events) == 3
    assert '"reason": "restart-cap-after-crash"' in events[-1]
