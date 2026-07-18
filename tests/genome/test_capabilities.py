import math

from squeeze.genome import (
    BlockRecord,
    CapabilityRegistry,
    Operation,
    Schedule,
    default_m5_registry,
)
from squeeze.search.one_block import stage1_fitness


def _schedule(operation: Operation) -> Schedule:
    return Schedule(
        1,
        "EleutherAI/pythia-160m",
        "50f5173d932e8e61f858120bcb800b97af589f46",
        "50f5173d932e8e61f858120bcb800b97af589f46",
        "onnxruntime-cpu",
        (BlockRecord("gpt_neox.layers.0", (operation,)),),
    )


def test_registry_accepts_only_proven_int4_and_int8_sequences() -> None:
    registry = default_m5_registry()

    int4 = registry.validate(
        _schedule(Operation("quant-k-bit", {"bits": 4}, 0, "onnx-matmul-nbits"))
    )
    int8 = registry.validate(
        _schedule(Operation("quant-k-bit", {"bits": 8}, 0, "onnx-dynamic-int8"))
    )

    assert int4.valid and int4.required_operators == ("MatMulNBits",)
    assert int8.valid and int8.required_operators == ("MatMulInteger",)


def test_unsupported_backend_or_ordered_sequence_hard_rejects() -> None:
    registry = default_m5_registry()
    fake = registry.validate(_schedule(Operation("quant-k-bit", {"bits": 4}, 0, "python-dequant")))
    multi = {
        **_schedule(Operation("quant-k-bit", {"bits": 4}, 0, "onnx-matmul-nbits")).to_dict(),
        "blocks": [
            {
                "path": "gpt_neox.layers.0",
                "operations": [
                    Operation("prune-magnitude-p%", 20.0, 0, "sparse").to_dict(),
                    Operation("quant-k-bit", {"bits": 4}, 1, "onnx-matmul-nbits").to_dict(),
                ],
            }
        ],
    }

    assert fake.valid is False
    assert registry.validate(Schedule.from_dict(multi)).valid is False
    assert stage1_fitness(374_998_696, 200_000_000, 0.1, capability_valid=False) == -math.inf


def test_non_finite_metrics_hard_reject() -> None:
    assert stage1_fitness(100, 50, float("nan"), capability_valid=True) == -math.inf
    assert stage1_fitness(100, 0, 0.0, capability_valid=True) == -math.inf
