from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from squeeze.genome.types import BlockRecord, ModelLayout, Operation, Schedule


ALLOWED_OPERATIONS = {
    "quant-k-bit",
    "prune-magnitude-p%",
    "prune-structured",
    "lowrank-r",
    "drop-block",
    "keep-fp16",
}
ALLOWED_BITS = (2, 3, 4, 5, 6, 8)
ALLOWED_GROUP_SIZES = (32, 64, 128, 256)


@dataclass(frozen=True)
class RepairResult:
    schedule: Schedule
    diff: tuple[str, ...]


def _nearest(value: int, allowed: tuple[int, ...]) -> int:
    return min(allowed, key=lambda item: (abs(item - value), -item))


def _normalize_operation(operation: Operation, layout: ModelLayout) -> Operation:
    if operation.op not in ALLOWED_OPERATIONS:
        raise ValueError(f"Unknown operation cannot be repaired: {operation.op}")
    if not operation.backend:
        raise ValueError(f"Operation backend cannot be empty: {operation.op}")
    strength: Any = operation.strength
    if operation.op == "quant-k-bit":
        if not isinstance(strength, dict) or "bits" not in strength:
            raise ValueError("quant-k-bit strength must contain bits")
        strength = dict(strength)
        strength["bits"] = _nearest(int(strength["bits"]), ALLOWED_BITS)
        if "group_size" in strength:
            strength["group_size"] = _nearest(int(strength["group_size"]), ALLOWED_GROUP_SIZES)
    elif operation.op == "prune-magnitude-p%":
        strength = min(100.0, max(0.0, float(strength)))
    elif operation.op == "prune-structured":
        if not isinstance(strength, str) or not strength:
            raise ValueError("prune-structured strength must name a pattern")
    elif operation.op == "lowrank-r":
        strength = min(layout.hidden_size, max(1, int(strength)))
    else:
        strength = None
    return Operation(operation.op, strength, operation.order, operation.backend)


def _repair_operations(
    operations: tuple[Operation, ...],
    layout: ModelLayout,
    *,
    path: str,
    diff: list[str],
) -> tuple[Operation, ...]:
    if not operations:
        diff.append(f"restored missing operations at {path} to keep-fp16")
        return (Operation("keep-fp16", None, 0, "native"),)
    ordered = sorted(enumerate(operations), key=lambda item: (item[1].order, item[0]))
    last_for_op: dict[str, tuple[int, Operation]] = {}
    for position, operation in ordered:
        last_for_op[operation.op] = (position, operation)
    if len(last_for_op) != len(operations):
        diff.append(f"removed duplicate operations at {path}")
    survivors = [item for item in ordered if last_for_op[item[1].op][0] == item[0]]
    exclusive = [item for item in survivors if item[1].op in {"keep-fp16", "drop-block"}]
    if exclusive:
        survivors = [max(exclusive, key=lambda item: (item[1].order, item[0]))]
        diff.append(f"made protection/drop operation exclusive at {path}")
    normalized = [_normalize_operation(item[1], layout) for item in survivors]
    repaired = tuple(
        Operation(operation.op, operation.strength, order, operation.backend)
        for order, operation in enumerate(normalized)
    )
    if repaired != operations:
        diff.append(f"normalized operations at {path}")
    return repaired


def repair_schedule(schedule: Schedule, layout: ModelLayout) -> RepairResult:
    if schedule.schema_version != 1:
        raise ValueError(f"Unsupported schedule schema: {schedule.schema_version}")
    diff: list[str] = []
    last_blocks: dict[str, BlockRecord] = {}
    for block in schedule.blocks:
        if block.path not in layout.all_paths:
            diff.append(f"removed unknown block {block.path}")
            continue
        if block.path in last_blocks:
            diff.append(f"kept last duplicate block {block.path}")
        last_blocks[block.path] = block
    repaired_blocks = []
    for path in layout.all_paths:
        block = last_blocks.get(path)
        operations = () if block is None else block.operations
        if block is None:
            diff.append(f"restored missing block {path}")
        repaired_blocks.append(
            BlockRecord(
                path,
                _repair_operations(operations, layout, path=path, diff=diff),
            )
        )
    repaired = Schedule(
        schema_version=schedule.schema_version,
        model_id=schedule.model_id,
        model_revision=schedule.model_revision,
        tokenizer_revision=schedule.tokenizer_revision,
        target_runtime=schedule.target_runtime,
        blocks=tuple(repaired_blocks),
    )
    return RepairResult(repaired, tuple(diff))
