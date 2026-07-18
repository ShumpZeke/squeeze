import pytest

from squeeze.search.tier1_joint import GGUFJointSchedule, build_joint_schedules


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
