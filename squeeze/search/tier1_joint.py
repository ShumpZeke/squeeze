from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class GGUFJointSchedule:
    """One protected-precision block plus one physically dropped block."""

    base_quant: str
    output_quant: str
    protected_block: int
    protected_quant: str
    dropped_block: int

    def __post_init__(self) -> None:
        if min(self.protected_block, self.dropped_block) < 0:
            raise ValueError("joint GGUF block indices must be nonnegative")
        if self.protected_block == self.dropped_block:
            raise ValueError("joint GGUF schedule cannot protect and drop the same block")

    @property
    def remapped_protected_block(self) -> int:
        return self.protected_block - (self.protected_block > self.dropped_block)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "remapped_protected_block": self.remapped_protected_block,
        }

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def quantize_arguments(self) -> tuple[str, ...]:
        return (
            "--output-tensor-type",
            self.output_quant,
            "--tensor-type",
            rf"^blk\.{self.remapped_protected_block}\.={self.protected_quant}",
            self.base_quant,
        )


def build_joint_schedules(
    *,
    block_count: int,
    primary_protected_block: int = 8,
    fallback_protected_block: int = 9,
) -> tuple[GGUFJointSchedule, ...]:
    if block_count <= max(primary_protected_block, fallback_protected_block):
        raise ValueError("joint GGUF seed blocks are outside the model")
    schedules = []
    for dropped in range(block_count):
        protected = (
            fallback_protected_block
            if dropped == primary_protected_block
            else primary_protected_block
        )
        schedules.append(
            GGUFJointSchedule(
                base_quant="Q4_K_M",
                output_quant="q6_k",
                protected_block=protected,
                protected_quant="q8_0",
                dropped_block=dropped,
            )
        )
    return tuple(schedules)
