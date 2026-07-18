from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re
from typing import Callable

from squeeze.genome import BlockRecord, ModelLayout, Operation, Schedule


MODEL_ID = "EleutherAI/pythia-160m"
MODEL_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"
LAYER_NODE_PATTERN = re.compile(r"/layers\.(\d+)/")


@dataclass(frozen=True)
class Stage1Measurement:
    artifact_bytes: int
    kl_divergence: float


@dataclass(frozen=True)
class EvaluatedCandidate:
    protected_block: str
    schedule: Schedule
    measurement: Stage1Measurement
    fitness: float


@dataclass(frozen=True)
class OneBlockSearchResult:
    champion: EvaluatedCandidate
    evaluations: tuple[EvaluatedCandidate, ...]


def _quant_operation(bits: int) -> Operation:
    if bits == 4:
        return Operation(
            "quant-k-bit",
            {"bits": 4, "block_size": 128, "family": "blockwise", "symmetric": True},
            0,
            "onnx-matmul-nbits",
        )
    if bits == 8:
        return Operation(
            "quant-k-bit",
            {"bits": 8, "family": "dynamic", "per_channel": True},
            0,
            "onnx-dynamic-int8",
        )
    raise ValueError(f"M5 one-block search supports only real INT4/INT8 operators: {bits}")


def build_one_block_anchor(layout: ModelLayout) -> Schedule:
    return Schedule(
        schema_version=1,
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        tokenizer_revision=MODEL_REVISION,
        target_runtime="onnxruntime-cpu",
        blocks=tuple(
            [BlockRecord(path, (_quant_operation(4),)) for path in layout.block_paths]
            + [BlockRecord(path, (_quant_operation(8),)) for path in layout.mandatory_paths]
        ),
    )


def _protect(anchor: Schedule, path: str) -> Schedule:
    blocks = tuple(
        BlockRecord(path, (_quant_operation(8),)) if block.path == path else block
        for block in anchor.blocks
    )
    return Schedule(
        anchor.schema_version,
        anchor.model_id,
        anchor.model_revision,
        anchor.tokenizer_revision,
        anchor.target_runtime,
        blocks,
    )


def one_block_candidates(anchor: Schedule, layout: ModelLayout) -> tuple[Schedule, ...]:
    return tuple(_protect(anchor, path) for path in layout.block_paths)


def stage1_fitness(
    size_fp16_bytes: int,
    artifact_bytes: int,
    kl_divergence: float,
    *,
    capability_valid: bool,
) -> float:
    if (
        not capability_valid
        or size_fp16_bytes <= 0
        or artifact_bytes <= 0
        or not math.isfinite(kl_divergence)
        or kl_divergence < 0
    ):
        return -math.inf
    return float(math.log2(size_fp16_bytes / artifact_bytes) - 2.0 * kl_divergence)


def _protected_path(schedule: Schedule, layout: ModelLayout) -> str:
    protected = [
        path
        for path in layout.block_paths
        if int(schedule.block(path).operations[0].strength["bits"]) == 8
    ]
    if len(protected) != 1:
        raise ValueError("One-block candidate must protect exactly one transformer block")
    return protected[0]


def run_one_block_search(
    *,
    layout: ModelLayout,
    evaluate: Callable[[Schedule], Stage1Measurement],
    seed: int,
    size_fp16_bytes: int,
) -> OneBlockSearchResult:
    candidates = list(one_block_candidates(build_one_block_anchor(layout), layout))
    random.Random(seed).shuffle(candidates)
    evaluations = []
    for candidate in candidates:
        measurement = evaluate(candidate)
        evaluations.append(
            EvaluatedCandidate(
                protected_block=_protected_path(candidate, layout),
                schedule=candidate,
                measurement=measurement,
                fitness=stage1_fitness(
                    size_fp16_bytes,
                    measurement.artifact_bytes,
                    measurement.kl_divergence,
                    capability_valid=True,
                ),
            )
        )
    champion = max(evaluations, key=lambda item: (item.fitness, item.protected_block))
    return OneBlockSearchResult(champion, tuple(evaluations))


def schedule_to_onnx_precisions(
    schedule: Schedule,
    weight_node_names: list[str],
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    covered_paths: set[str] = set()
    for node_name in weight_node_names:
        layer_match = LAYER_NODE_PATTERN.search(node_name)
        if layer_match:
            path = f"gpt_neox.layers.{int(layer_match.group(1))}"
        elif "/embed_out/" in node_name:
            path = "embed_out"
        else:
            raise ValueError(f"Weight node has no registered genome target: {node_name}")
        operation = schedule.block(path).operations
        if len(operation) != 1 or operation[0].op != "quant-k-bit":
            raise ValueError(f"ONNX schedule target is not one registered quant operation: {path}")
        bits = int(operation[0].strength["bits"])
        if bits not in {4, 8}:
            raise ValueError(f"ONNX M5 runtime has no registered precision for {bits} bits")
        mapping[node_name] = f"int{bits}"
        covered_paths.add(path)
    missing = {block.path for block in schedule.blocks} - covered_paths
    if missing:
        raise ValueError(f"Schedule targets have no ONNX weight nodes: {sorted(missing)}")
    return mapping
