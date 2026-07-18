from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence


class WatchdogDecision(str, Enum):
    WAIT = "wait"
    RESTART = "restart"
    PARK = "park"


@dataclass(frozen=True)
class WatchdogRunResult:
    status: str
    returncode: int | None
    restart_count: int
    checkpoint_path: str
    event_log_path: str


def decide_watchdog_action(
    *,
    age_seconds: float,
    restart_count: int,
    stale_after_seconds: float = 1800.0,
    maximum_restarts: int = 3,
) -> WatchdogDecision:
    if age_seconds < 0 or restart_count < 0:
        raise ValueError("Watchdog age and restart count cannot be negative")
    if age_seconds <= stale_after_seconds:
        return WatchdogDecision.WAIT
    if restart_count >= maximum_restarts:
        return WatchdogDecision.PARK
    return WatchdogDecision.RESTART


def _checkpoint_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "at_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _terminate_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def run_with_watchdog(
    *,
    command: Sequence[str],
    checkpoint_path: Path,
    event_log_path: Path,
    cwd: Path | None = None,
    stale_after_seconds: float = 1800.0,
    maximum_restarts: int = 3,
    poll_seconds: float = 5.0,
    time_limit_seconds: float | None = None,
) -> WatchdogRunResult:
    if not command:
        raise ValueError("Watchdog command cannot be empty")
    if stale_after_seconds <= 0 or poll_seconds <= 0 or maximum_restarts < 0:
        raise ValueError("Watchdog timing and restart settings are invalid")
    if time_limit_seconds is not None and time_limit_seconds <= 0:
        raise ValueError("Watchdog time limit must be positive")

    checkpoint_path = checkpoint_path.resolve()
    event_log_path = event_log_path.resolve()
    restart_count = 0
    night_started = time.monotonic()
    while True:
        signature = _checkpoint_signature(checkpoint_path)
        last_progress = time.monotonic()
        process = subprocess.Popen(list(command), cwd=cwd)
        _append_event(
            event_log_path,
            {
                "event": "started" if restart_count == 0 else "restarted",
                "pid": process.pid,
                "restart_count": restart_count,
                "command": list(command),
                "checkpoint_signature": signature,
            },
        )

        while True:
            returncode = process.poll()
            now = time.monotonic()
            current_signature = _checkpoint_signature(checkpoint_path)
            if current_signature != signature:
                signature = current_signature
                last_progress = now
                _append_event(
                    event_log_path,
                    {
                        "event": "checkpoint-progress",
                        "pid": process.pid,
                        "restart_count": restart_count,
                        "checkpoint_signature": signature,
                    },
                )

            if returncode is not None:
                status = "completed" if returncode == 0 else "crashed"
                _append_event(
                    event_log_path,
                    {
                        "event": status,
                        "pid": process.pid,
                        "returncode": returncode,
                        "restart_count": restart_count,
                        "checkpoint_signature": signature,
                    },
                )
                if returncode == 0:
                    return WatchdogRunResult(
                        status=status,
                        returncode=returncode,
                        restart_count=restart_count,
                        checkpoint_path=str(checkpoint_path),
                        event_log_path=str(event_log_path),
                    )
                decision = decide_watchdog_action(
                    age_seconds=stale_after_seconds + 1,
                    restart_count=restart_count,
                    stale_after_seconds=stale_after_seconds,
                    maximum_restarts=maximum_restarts,
                )
                if decision == WatchdogDecision.PARK:
                    _append_event(
                        event_log_path,
                        {
                            "event": "parked",
                            "reason": "restart-cap-after-crash",
                            "returncode": returncode,
                            "restart_count": restart_count,
                            "checkpoint_signature": signature,
                        },
                    )
                    return WatchdogRunResult(
                        status="parked",
                        returncode=returncode,
                        restart_count=restart_count,
                        checkpoint_path=str(checkpoint_path),
                        event_log_path=str(event_log_path),
                    )
                restart_count += 1
                break

            if time_limit_seconds is not None and now - night_started >= time_limit_seconds:
                _terminate_process(process)
                _append_event(
                    event_log_path,
                    {
                        "event": "parked",
                        "reason": "time-limit",
                        "restart_count": restart_count,
                        "checkpoint_signature": signature,
                    },
                )
                return WatchdogRunResult(
                    status="parked",
                    returncode=None,
                    restart_count=restart_count,
                    checkpoint_path=str(checkpoint_path),
                    event_log_path=str(event_log_path),
                )

            decision = decide_watchdog_action(
                age_seconds=now - last_progress,
                restart_count=restart_count,
                stale_after_seconds=stale_after_seconds,
                maximum_restarts=maximum_restarts,
            )
            if decision != WatchdogDecision.WAIT:
                _terminate_process(process)
                if decision == WatchdogDecision.PARK:
                    _append_event(
                        event_log_path,
                        {
                            "event": "parked",
                            "reason": "stale-checkpoint-restart-cap",
                            "restart_count": restart_count,
                            "checkpoint_age_seconds": now - last_progress,
                            "checkpoint_signature": signature,
                        },
                    )
                    return WatchdogRunResult(
                        status="parked",
                        returncode=None,
                        restart_count=restart_count,
                        checkpoint_path=str(checkpoint_path),
                        event_log_path=str(event_log_path),
                    )
                _append_event(
                    event_log_path,
                    {
                        "event": "killed-stale",
                        "restart_count": restart_count,
                        "checkpoint_age_seconds": now - last_progress,
                        "checkpoint_signature": signature,
                    },
                )
                restart_count += 1
                break
            time.sleep(poll_seconds)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a command under the SQUEEZE checkpoint watchdog")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--event-log", required=True, type=Path)
    parser.add_argument("--cwd", type=Path)
    parser.add_argument("--stale-seconds", type=float, default=1800.0)
    parser.add_argument("--max-restarts", type=int, default=3)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--hours", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    result = run_with_watchdog(
        command=command,
        checkpoint_path=args.checkpoint,
        event_log_path=args.event_log,
        cwd=args.cwd,
        stale_after_seconds=args.stale_seconds,
        maximum_restarts=args.max_restarts,
        poll_seconds=args.poll_seconds,
        time_limit_seconds=None if args.hours is None else args.hours * 3600,
    )
    print(json.dumps(asdict(result), sort_keys=True))
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
