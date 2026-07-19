import random

import pytest

from squeeze.candidates.gguf_adapter import build_quantize_argv
from squeeze.candidates.layer_schedule import (
    QUANT_LADDER,
    TENSOR_CLASSES,
    LayerSchedule,
    crossover,
    perturb,
    swap_blocks,
)


def _schedule(**kwargs) -> LayerSchedule:
    defaults = dict(base_type="Q4_K_M", block_count=12)
    defaults.update(kwargs)
    return LayerSchedule(**defaults)


def test_valid_schedule_and_effective_types():
    schedule = _schedule(overrides=((3, "ffn_down", "Q6_K"),))
    assert schedule.validate() == []
    assert schedule.effective_type(3, "ffn_down") == "Q6_K"
    assert schedule.effective_type(3, "attn_qkv") == "Q4_K_M"
    assert schedule.effective_type(0, "ffn_down") == "Q4_K_M"


def test_validation_rejects_bad_entries():
    bad = _schedule(
        overrides=(
            (99, "ffn_down", "Q6_K"),
            (1, "bogus", "Q6_K"),
            (2, "ffn_up", "Q4_K_M"),
        )
    )
    errors = bad.validate()
    assert any("out of range" in e for e in errors)
    assert any("unknown tensor class" in e for e in errors)
    assert any("redundant override" in e for e in errors)


def test_with_assignment_add_update_remove():
    schedule = _schedule()
    added = schedule.with_assignment(2, "attn_qkv", "Q6_K")
    assert added.effective_type(2, "attn_qkv") == "Q6_K"
    updated = added.with_assignment(2, "attn_qkv", "Q8_0")
    assert updated.effective_type(2, "attn_qkv") == "Q8_0"
    removed = updated.with_assignment(2, "attn_qkv", "Q4_K_M")
    assert removed.overrides == ()


def test_to_candidate_builds_blk_patterns_and_argv():
    schedule = _schedule(overrides=((0, "attn_qkv", "Q8_0"), (11, "ffn_down", "Q2_K")))
    config = schedule.to_candidate("m.gguf", token_embedding_type="Q8_0")
    assert config.validate() == []
    patterns = dict(config.quantization.per_tensor_overrides)
    assert patterns["blk.0.attn_qkv"] == "Q8_0"
    assert patterns["blk.11.ffn_down"] == "Q2_K"
    argv = build_quantize_argv(config, "out.gguf", imatrix_path="im.dat", quantize_exe="q.exe")
    assert "blk.0.attn_qkv=Q8_0" in argv


def test_perturb_moves_exactly_one_assignment_one_step():
    rng = random.Random(7)
    schedule = _schedule()
    mutated = perturb(schedule, rng)
    assert mutated.validate() == []
    changed = [
        (b, c)
        for b in range(schedule.block_count)
        for c in TENSOR_CLASSES
        if mutated.effective_type(b, c) != schedule.effective_type(b, c)
    ]
    assert len(changed) == 1
    block, cls = changed[0]
    old = QUANT_LADDER.index(schedule.effective_type(block, cls))
    new = QUANT_LADDER.index(mutated.effective_type(block, cls))
    assert abs(new - old) == 1


def test_perturb_is_deterministic_under_seed():
    a = perturb(_schedule(), random.Random(123))
    b = perturb(_schedule(), random.Random(123))
    assert a == b


def test_swap_blocks_exchanges_assignments():
    rng = random.Random(3)
    schedule = _schedule(overrides=((0, "ffn_down", "Q8_0"),))
    swapped = swap_blocks(schedule, rng)
    assert swapped.validate() == []
    donors = [
        b for b in range(schedule.block_count)
        if swapped.effective_type(b, "ffn_down") == "Q8_0"
    ]
    assert len(donors) == 1


def test_crossover_mixes_parents_and_validates():
    rng = random.Random(11)
    first = _schedule(overrides=((0, "attn_qkv", "Q8_0"), (5, "ffn_up", "Q2_K")))
    second = _schedule(overrides=((0, "attn_qkv", "Q6_K"), (7, "ffn_down", "Q3_K_M")))
    child = crossover(first, second, rng)
    assert child.validate() == []
    assert child.effective_type(0, "attn_qkv") in {"Q8_0", "Q6_K"}


def test_crossover_requires_matching_geometry():
    with pytest.raises(ValueError):
        crossover(_schedule(), _schedule(block_count=6), random.Random(1))
