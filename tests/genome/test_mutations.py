import random

from squeeze.genome import (
    BlockRecord,
    ModelLayout,
    Operation,
    Schedule,
    crossover_interval,
    perturb_one_layer,
    reorder_operations,
    swap_layer_schedules,
)


LAYOUT = ModelLayout(tuple(f"gpt_neox.layers.{index}" for index in range(4)), ("embed_out",), 768)


def _operation(bits: int) -> Operation:
    backend = "onnx-matmul-nbits" if bits == 4 else "onnx-dynamic-int8"
    return Operation("quant-k-bit", {"bits": bits}, 0, backend)


def _schedule(bits: tuple[int, ...]) -> Schedule:
    return Schedule(
        1,
        "model",
        "revision",
        "tokenizer",
        "onnxruntime-cpu",
        tuple(
            [BlockRecord(path, (_operation(bit),)) for path, bit in zip(LAYOUT.block_paths, bits)]
            + [BlockRecord("embed_out", (_operation(8),))]
        ),
    )


def test_perturb_is_seeded_and_changes_exactly_one_layer() -> None:
    original = _schedule((4, 4, 4, 4))

    first = perturb_one_layer(original, LAYOUT, random.Random(7))
    second = perturb_one_layer(original, LAYOUT, random.Random(7))

    assert first == second
    changed = [
        path
        for path in LAYOUT.block_paths
        if first.block(path).operations != original.block(path).operations
    ]
    assert len(changed) == 1


def test_swap_exchanges_complete_compatible_layer_schedules() -> None:
    original = _schedule((4, 8, 4, 4))

    swapped = swap_layer_schedules(
        original,
        LAYOUT,
        "gpt_neox.layers.0",
        "gpt_neox.layers.1",
    )

    assert swapped.block("gpt_neox.layers.0").operations == original.block("gpt_neox.layers.1").operations
    assert swapped.block("gpt_neox.layers.1").operations == original.block("gpt_neox.layers.0").operations
    assert swapped.block("embed_out") == original.block("embed_out")


def test_crossover_copies_one_contiguous_interval() -> None:
    low = _schedule((4, 4, 4, 4))
    high = _schedule((8, 8, 8, 8))

    child = crossover_interval(low, high, LAYOUT, start=1, stop=3)

    assert [child.block(path).operations[0].strength["bits"] for path in LAYOUT.block_paths] == [
        4,
        8,
        8,
        4,
    ]


def test_reorder_changes_order_without_losing_operations() -> None:
    block = BlockRecord(
        "gpt_neox.layers.0",
        (
            Operation("prune-magnitude-p%", 20.0, 0, "sparse"),
            Operation("quant-k-bit", {"bits": 8}, 1, "onnx-dynamic-int8"),
        ),
    )
    schedule = Schedule(1, "model", "revision", "tokenizer", "onnxruntime-cpu", (block,))

    reordered = reorder_operations(schedule, "gpt_neox.layers.0", 0, 1)

    assert [operation.op for operation in reordered.blocks[0].operations] == [
        "quant-k-bit",
        "prune-magnitude-p%",
    ]
    assert [operation.order for operation in reordered.blocks[0].operations] == [0, 1]

