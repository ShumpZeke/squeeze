import pytest

from squeeze.genome import BlockRecord, ModelLayout, Operation, Schedule, repair_schedule


LAYOUT = ModelLayout(
    block_paths=("gpt_neox.layers.0", "gpt_neox.layers.1"),
    mandatory_paths=("embed_out",),
    hidden_size=768,
)


def _raw(blocks: tuple[BlockRecord, ...]) -> Schedule:
    return Schedule(1, "model", "revision", "tokenizer", "onnxruntime-cpu", blocks)


def test_repair_restores_paths_keeps_last_duplicates_clamps_and_renumbers() -> None:
    raw = _raw(
        (
            BlockRecord(
                "gpt_neox.layers.0",
                (Operation("quant-k-bit", {"bits": 3}, 0, "old-backend"),),
            ),
            BlockRecord(
                "gpt_neox.layers.0",
                (
                    Operation("quant-k-bit", {"bits": 7, "group_size": 100}, 8, "new-backend"),
                    Operation("quant-k-bit", {"bits": 4}, 2, "discarded-backend"),
                    Operation("prune-magnitude-p%", 140.0, 6, "sparse-backend"),
                ),
            ),
            BlockRecord("unknown.path", (Operation("keep-fp16", None, 0, "native"),)),
        )
    )

    repaired = repair_schedule(raw, LAYOUT)
    by_path = {block.path: block for block in repaired.schedule.blocks}

    assert tuple(by_path) == (*LAYOUT.block_paths, *LAYOUT.mandatory_paths)
    layer_zero = by_path["gpt_neox.layers.0"]
    assert [operation.op for operation in layer_zero.operations] == [
        "prune-magnitude-p%",
        "quant-k-bit",
    ]
    assert [operation.order for operation in layer_zero.operations] == [0, 1]
    assert layer_zero.operations[0].strength == 100.0
    assert layer_zero.operations[1].strength == {"bits": 8, "group_size": 128}
    assert layer_zero.operations[1].backend == "new-backend"
    assert by_path["gpt_neox.layers.1"].operations[0].op == "keep-fp16"
    assert by_path["embed_out"].operations[0].op == "keep-fp16"
    assert repaired.diff


def test_keep_or_drop_block_excludes_every_other_operation_and_later_wins() -> None:
    raw = _raw(
        (
            BlockRecord(
                "gpt_neox.layers.0",
                (
                    Operation("keep-fp16", None, 1, "native"),
                    Operation("quant-k-bit", {"bits": 4}, 2, "onnx-matmul-nbits"),
                    Operation("drop-block", None, 3, "structural"),
                ),
            ),
        )
    )

    repaired = repair_schedule(raw, LAYOUT)
    block = repaired.schedule.blocks[0]

    assert block.operations == (Operation("drop-block", None, 0, "structural"),)


def test_unknown_operation_is_not_semantically_repaired() -> None:
    raw = _raw(
        (BlockRecord("gpt_neox.layers.0", (Operation("magic-compress", 1, 0, "fake"),)),)
    )

    with pytest.raises(ValueError, match="Unknown operation"):
        repair_schedule(raw, LAYOUT)

