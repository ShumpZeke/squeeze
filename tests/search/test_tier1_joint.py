import subprocess

import pytest

from squeeze.search.tier1_joint import GGUFJointSchedule, build_joint_schedules
from squeeze.search.tier1_joint_pipeline import (
    _load_measurement_cache,
    _resolve_measurement_commit,
    _write_measurement_cache,
)


def test_joint_schedule_covers_every_drop_and_remaps_protection() -> None:
    schedules = build_joint_schedules(block_count=12)

    assert len(schedules) == 12
    assert {item.dropped_block for item in schedules} == set(range(12))
    assert len({item.fingerprint() for item in schedules}) == 12
    assert next(item for item in schedules if item.dropped_block == 0).remapped_protected_block == 7
    assert next(item for item in schedules if item.dropped_block == 11).remapped_protected_block == 8
    dropped_eight = next(item for item in schedules if item.dropped_block == 8)
    assert dropped_eight.protected_block == 9
    assert dropped_eight.remapped_protected_block == 8


def test_joint_schedule_rejects_protecting_the_dropped_block() -> None:
    with pytest.raises(ValueError, match="same block"):
        GGUFJointSchedule("Q4_K_M", "q6_k", 8, "q8_0", 8)


def test_joint_measurement_cache_is_atomic_and_identity_bound(tmp_path) -> None:
    path = tmp_path / "measurement.json"
    identity = {"commit": "abc", "schedule": {"drop": 3}}
    measurement = {"artifact": {"bytes": 123}, "speed": 42.0}

    _write_measurement_cache(
        path,
        identity_components=identity,
        measurement=measurement,
    )

    assert _load_measurement_cache(path, identity_components=identity) == measurement
    assert _load_measurement_cache(
        path,
        identity_components={"commit": "changed"},
    ) is None
    assert not path.with_suffix(".tmp").exists()

    path.write_text(path.read_text(encoding="utf-8").replace("42.0", "99.0"), encoding="utf-8")
    assert _load_measurement_cache(path, identity_components=identity) is None


def test_joint_measurement_resume_commit_must_exist_and_be_ancestor() -> None:
    current = _resolve_measurement_commit(None)

    assert _resolve_measurement_commit(current[:12]) == current
    with pytest.raises(subprocess.CalledProcessError):
        _resolve_measurement_commit("0" * 40)
