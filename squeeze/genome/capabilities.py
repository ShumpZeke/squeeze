from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from squeeze.genome.types import Operation, Schedule


@dataclass(frozen=True)
class CapabilityResult:
    valid: bool
    reason: str | None
    required_operators: tuple[str, ...]


def _operation_signature(operation: Operation) -> tuple[str, int | None, str]:
    bits = None
    if operation.op == "quant-k-bit" and isinstance(operation.strength, dict):
        bits = int(operation.strength.get("bits", -1))
    return operation.op, bits, operation.backend


class CapabilityRegistry:
    def __init__(
        self,
        *,
        model_id: str,
        model_revision: str,
        tokenizer_revision: str,
        target_runtime: str,
    ) -> None:
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = tokenizer_revision
        self.target_runtime = target_runtime
        self._sequences: dict[tuple[tuple[str, int | None, str], ...], tuple[str, ...]] = {}

    def register(
        self,
        sequence: tuple[tuple[str, int | None, str], ...],
        *,
        operators: tuple[str, ...],
    ) -> None:
        if not sequence or not operators:
            raise ValueError("Capability entries require an operation sequence and real operators")
        self._sequences[sequence] = operators

    def validate(self, schedule: Schedule) -> CapabilityResult:
        identity = (
            schedule.model_id,
            schedule.model_revision,
            schedule.tokenizer_revision,
            schedule.target_runtime,
        )
        expected = (
            self.model_id,
            self.model_revision,
            self.tokenizer_revision,
            self.target_runtime,
        )
        if identity != expected:
            return CapabilityResult(False, "schedule identity does not match capability registry", ())
        required: list[str] = []
        for block in schedule.blocks:
            sequence = tuple(_operation_signature(operation) for operation in block.operations)
            operators = self._sequences.get(sequence)
            if operators is None:
                return CapabilityResult(
                    False,
                    f"unregistered ordered operation sequence at {block.path}: {sequence}",
                    (),
                )
            required.extend(operators)
        return CapabilityResult(True, None, tuple(required))


def default_m5_registry() -> CapabilityRegistry:
    revision = "50f5173d932e8e61f858120bcb800b97af589f46"
    registry = CapabilityRegistry(
        model_id="EleutherAI/pythia-160m",
        model_revision=revision,
        tokenizer_revision=revision,
        target_runtime="onnxruntime-cpu",
    )
    registry.register(
        (("quant-k-bit", 4, "onnx-matmul-nbits"),),
        operators=("MatMulNBits",),
    )
    registry.register(
        (("quant-k-bit", 8, "onnx-dynamic-int8"),),
        operators=("MatMulInteger",),
    )
    return registry
