"""Per-layer quantization schedules: the search space that makes SQUEEZE
more than a converter.

A LayerSchedule assigns a quant type per (block, tensor-class) on top of a
base type, expressed through llama-quantize --tensor-type "blk.N.<class>"
overrides (pattern proven by the M6 protected-block pipeline). Mutation
operators implement the ADR-1 genome moves: perturb one assignment along
the ladder, swap two blocks' assignments, and per-block crossover.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from squeeze.candidates.schema import CandidateConfig, QuantizationSpec, RuntimeSpec

# Quantizable tensor classes per GPT-NeoX (Pythia) block in GGUF.
TENSOR_CLASSES = ("attn_qkv", "attn_output", "ffn_up", "ffn_down")

# Monotone quality/size ladder of raw ggml TENSOR types (what --tensor-type
# actually parses; recipe names like Q5_K_M are rejected by llama-quantize).
QUANT_LADDER = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0")

# Ladder position that stands for "no override" under each base recipe.
BASE_LADDER_TYPE = {
    "Q2_K": "q2_k", "Q2_K_S": "q2_k",
    "Q3_K_S": "q3_k", "Q3_K_M": "q3_k", "Q3_K_L": "q3_k",
    "Q4_K_S": "q4_k", "Q4_K_M": "q4_k", "Q4_0": "q4_0",
    "Q5_K_S": "q5_k", "Q5_K_M": "q5_k",
    "Q6_K": "q6_k", "Q8_0": "q8_0",
}


@dataclass(frozen=True)
class LayerSchedule:
    base_type: str
    block_count: int
    # Sorted (block, tensor_class, qtype); only entries differing from base.
    overrides: tuple[tuple[int, str, str], ...] = ()
    use_imatrix: bool = True

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.base_type not in BASE_LADDER_TYPE:
            errors.append(f"base_type {self.base_type!r} has no ladder equivalent")
        if self.block_count < 1:
            errors.append("block_count < 1")
        base_ladder = BASE_LADDER_TYPE.get(self.base_type)
        seen: set[tuple[int, str]] = set()
        for block, tensor_class, qtype in self.overrides:
            if not 0 <= block < self.block_count:
                errors.append(f"override block {block} out of range")
            if tensor_class not in TENSOR_CLASSES:
                errors.append(f"unknown tensor class {tensor_class!r}")
            if qtype not in QUANT_LADDER:
                errors.append(f"override type {qtype!r} not on the ladder")
            if qtype == base_ladder:
                errors.append(f"redundant override ({block},{tensor_class}) equals base")
            if (block, tensor_class) in seen:
                errors.append(f"duplicate override ({block},{tensor_class})")
            seen.add((block, tensor_class))
        if tuple(sorted(self.overrides)) != self.overrides:
            errors.append("overrides not sorted")
        return errors

    def effective_type(self, block: int, tensor_class: str) -> str:
        for b, c, q in self.overrides:
            if b == block and c == tensor_class:
                return q
        return BASE_LADDER_TYPE[self.base_type]

    def with_assignment(self, block: int, tensor_class: str, qtype: str) -> "LayerSchedule":
        rest = tuple(
            (b, c, q) for b, c, q in self.overrides if (b, c) != (block, tensor_class)
        )
        if qtype != BASE_LADDER_TYPE[self.base_type]:
            rest = rest + ((block, tensor_class, qtype),)
        return replace(self, overrides=tuple(sorted(rest)))

    def to_candidate(
        self,
        source_model: str,
        runtime: RuntimeSpec | None = None,
        token_embedding_type: str | None = None,
        output_tensor_type: str | None = None,
    ) -> CandidateConfig:
        patterns = tuple(
            (f"blk.{block}.{tensor_class}", qtype)
            for block, tensor_class, qtype in self.overrides
        )
        return CandidateConfig(
            source_model=source_model,
            quantization=QuantizationSpec(
                default_type=self.base_type,
                token_embedding_type=token_embedding_type,
                output_tensor_type=output_tensor_type,
                per_tensor_overrides=patterns,
                use_imatrix=self.use_imatrix,
            ),
            runtime=runtime or RuntimeSpec(),
        )


def perturb(schedule: LayerSchedule, rng: random.Random) -> LayerSchedule:
    """Move one (block, class) assignment one ladder step up or down."""
    block = rng.randrange(schedule.block_count)
    tensor_class = rng.choice(TENSOR_CLASSES)
    current = schedule.effective_type(block, tensor_class)
    index = QUANT_LADDER.index(current)
    candidates = [i for i in (index - 1, index + 1) if 0 <= i < len(QUANT_LADDER)]
    new_type = QUANT_LADDER[rng.choice(candidates)]
    return schedule.with_assignment(block, tensor_class, new_type)


def swap_blocks(schedule: LayerSchedule, rng: random.Random) -> LayerSchedule:
    """Exchange the full assignments of two random blocks."""
    if schedule.block_count < 2:
        return schedule
    a, b = rng.sample(range(schedule.block_count), 2)
    result = schedule
    for tensor_class in TENSOR_CLASSES:
        type_a = schedule.effective_type(a, tensor_class)
        type_b = schedule.effective_type(b, tensor_class)
        result = result.with_assignment(a, tensor_class, type_b)
        result = result.with_assignment(b, tensor_class, type_a)
    return result


def crossover(
    first: LayerSchedule, second: LayerSchedule, rng: random.Random
) -> LayerSchedule:
    """Per-block uniform crossover between two schedules with equal geometry."""
    if (
        first.block_count != second.block_count
        or first.base_type != second.base_type
        or first.use_imatrix != second.use_imatrix
    ):
        raise ValueError("crossover requires matching base_type, block_count, imatrix")
    result = first
    for block in range(first.block_count):
        parent = first if rng.random() < 0.5 else second
        for tensor_class in TENSOR_CLASSES:
            result = result.with_assignment(
                block, tensor_class, parent.effective_type(block, tensor_class)
            )
    return result
