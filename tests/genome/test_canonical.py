import json

from squeeze.genome import BlockRecord, Operation, Schedule


def _schedule(blocks: tuple[BlockRecord, ...]) -> Schedule:
    return Schedule(
        schema_version=1,
        model_id="EleutherAI/pythia-160m",
        model_revision="model-revision",
        tokenizer_revision="tokenizer-revision",
        target_runtime="onnxruntime-cpu",
        blocks=blocks,
    )


def test_canonical_json_sorts_blocks_and_strength_keys() -> None:
    operation_a = Operation(
        op="quant-k-bit",
        strength={"group_size": 128, "bits": 4, "family": "blockwise"},
        order=0,
        backend="onnx-matmul-nbits",
    )
    operation_b = Operation(
        op="quant-k-bit",
        strength={"family": "blockwise", "bits": 4, "group_size": 128},
        order=0,
        backend="onnx-matmul-nbits",
    )
    first = _schedule(
        (
            BlockRecord("gpt_neox.layers.1", (operation_a,)),
            BlockRecord("gpt_neox.layers.0", (operation_a,)),
        )
    )
    second = _schedule(
        (
            BlockRecord("gpt_neox.layers.0", (operation_b,)),
            BlockRecord("gpt_neox.layers.1", (operation_b,)),
        )
    )

    assert first.canonical_json() == second.canonical_json()
    assert first.fingerprint() == second.fingerprint()
    assert json.loads(first.canonical_json())["blocks"][0]["path"] == "gpt_neox.layers.0"


def test_schedule_round_trip_preserves_identity_and_order() -> None:
    original = _schedule(
        (
            BlockRecord(
                "gpt_neox.layers.0",
                (
                    Operation("prune-magnitude-p%", 25.0, 0, "sparse-backend"),
                    Operation("quant-k-bit", {"bits": 8}, 1, "onnx-dynamic-int8"),
                ),
            ),
        )
    )

    restored = Schedule.from_dict(json.loads(original.canonical_json()))

    assert restored == original
    assert restored.fingerprint() == original.fingerprint()

