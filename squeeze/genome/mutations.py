from __future__ import annotations

import random

from squeeze.genome.repair import ALLOWED_BITS
from squeeze.genome.types import BlockRecord, ModelLayout, Operation, Schedule


def _replace_block(schedule: Schedule, replacement: BlockRecord) -> Schedule:
    blocks = tuple(replacement if block.path == replacement.path else block for block in schedule.blocks)
    if blocks == schedule.blocks:
        raise ValueError(f"Schedule has no block to replace: {replacement.path}")
    return Schedule(
        schedule.schema_version,
        schedule.model_id,
        schedule.model_revision,
        schedule.tokenizer_revision,
        schedule.target_runtime,
        blocks,
    )


def perturb_one_layer(schedule: Schedule, layout: ModelLayout, rng: random.Random) -> Schedule:
    path = rng.choice(layout.block_paths)
    block = schedule.block(path)
    if len(block.operations) != 1 or block.operations[0].op != "quant-k-bit":
        raise ValueError("Default perturbation currently requires one quant-k-bit operation")
    operation = block.operations[0]
    strength = dict(operation.strength)
    current = int(strength["bits"])
    choices = [bits for bits in ALLOWED_BITS if bits != current]
    bits = rng.choice(choices)
    strength["bits"] = bits
    backend = (
        "onnx-matmul-nbits"
        if bits == 4
        else "onnx-dynamic-int8"
        if bits == 8
        else operation.backend
    )
    return _replace_block(
        schedule,
        BlockRecord(path, (Operation("quant-k-bit", strength, 0, backend),)),
    )


def swap_layer_schedules(
    schedule: Schedule,
    layout: ModelLayout,
    first_path: str,
    second_path: str,
) -> Schedule:
    if first_path == second_path or first_path not in layout.block_paths or second_path not in layout.block_paths:
        raise ValueError("Layer swap requires two distinct compatible transformer blocks")
    first = schedule.block(first_path)
    second = schedule.block(second_path)
    blocks = tuple(
        BlockRecord(block.path, second.operations)
        if block.path == first_path
        else BlockRecord(block.path, first.operations)
        if block.path == second_path
        else block
        for block in schedule.blocks
    )
    return Schedule(
        schedule.schema_version,
        schedule.model_id,
        schedule.model_revision,
        schedule.tokenizer_revision,
        schedule.target_runtime,
        blocks,
    )


def crossover_interval(
    first: Schedule,
    second: Schedule,
    layout: ModelLayout,
    *,
    start: int,
    stop: int,
) -> Schedule:
    if first.to_dict() | {"blocks": []} != second.to_dict() | {"blocks": []}:
        raise ValueError("Crossover parents have incompatible schedule identities")
    if not 0 <= start < stop <= len(layout.block_paths):
        raise ValueError("Crossover interval is outside the transformer block vector")
    copied = set(layout.block_paths[start:stop])
    blocks = tuple(
        second.block(block.path) if block.path in copied else block for block in first.blocks
    )
    return Schedule(
        first.schema_version,
        first.model_id,
        first.model_revision,
        first.tokenizer_revision,
        first.target_runtime,
        blocks,
    )


def reorder_operations(schedule: Schedule, path: str, first: int, second: int) -> Schedule:
    block = schedule.block(path)
    operations = list(block.operations)
    if first == second or not 0 <= first < len(operations) or not 0 <= second < len(operations):
        raise ValueError("Reorder indexes must name two distinct operations")
    operations[first], operations[second] = operations[second], operations[first]
    normalized = tuple(
        Operation(operation.op, operation.strength, order, operation.backend)
        for order, operation in enumerate(operations)
    )
    return _replace_block(schedule, BlockRecord(path, normalized))
