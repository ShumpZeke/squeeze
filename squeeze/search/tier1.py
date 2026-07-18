from __future__ import annotations

from dataclasses import dataclass
import math
import random
import re

from squeeze.genome import BlockRecord, Operation, Schedule
from squeeze.search.one_block import MODEL_ID, MODEL_REVISION


LAYER_NODE_PATTERN = re.compile(r"/layers\.(\d+)/")
ROLE_SUFFIXES = (
    ("/attention/query_key_value/MatMul", "attention.query_key_value"),
    ("/attention/dense/MatMul", "attention.dense"),
    ("/mlp/dense_h_to_4h/MatMul", "mlp.dense_h_to_4h"),
    ("/mlp/dense_4h_to_h/MatMul", "mlp.dense_4h_to_h"),
)


@dataclass(frozen=True, order=True)
class PrecisionSpec:
    label: str
    bits: int
    block_size: int | None
    backend: str


@dataclass(frozen=True)
class FullFitness:
    fitness: float
    size_term: float
    speed_term: float
    kl_term: float
    perplexity_penalty: float
    perplexity_degradation_percent: float
    hard_rejected: bool
    rejection_reasons: tuple[str, ...]


def full_fitness(
    *,
    source_bytes: int,
    artifact_bytes: int,
    candidate_tok_per_s: float,
    reference_tok_per_s: float,
    kl_divergence: float,
    candidate_perplexity: float,
    reference_perplexity: float,
    peak_ram_bytes: int,
    max_peak_ram_bytes: int,
    runtime_valid: bool,
) -> FullFitness:
    """Compute ADR-2 fitness and its fail-closed hard-rejection decision."""
    numeric = (
        source_bytes,
        artifact_bytes,
        candidate_tok_per_s,
        reference_tok_per_s,
        kl_divergence,
        candidate_perplexity,
        reference_perplexity,
        peak_ram_bytes,
        max_peak_ram_bytes,
    )
    invalid_metric = (
        any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numeric)
        or any(not math.isfinite(float(value)) for value in numeric)
        or source_bytes <= 0
        or artifact_bytes <= 0
        or candidate_tok_per_s <= 0
        or reference_tok_per_s <= 0
        or kl_divergence < 0
        or candidate_perplexity <= 0
        or reference_perplexity <= 0
        or peak_ram_bytes < 0
        or max_peak_ram_bytes <= 0
    )
    reasons: list[str] = []
    if invalid_metric:
        reasons.append("invalid-metric")
        return FullFitness(-math.inf, math.nan, math.nan, math.nan, math.nan, math.nan, True, tuple(reasons))

    ppl_degradation = (
        (float(candidate_perplexity) - float(reference_perplexity))
        / float(reference_perplexity)
        * 100.0
    )
    size_term = math.log2(float(source_bytes) / float(artifact_bytes))
    speed_term = 0.5 * math.log2(float(candidate_tok_per_s) / float(reference_tok_per_s))
    kl_term = -2.0 * float(kl_divergence)
    perplexity_penalty = -max(0.0, ppl_degradation - 1.0)
    if not runtime_valid:
        reasons.append("runtime-invalid")
    if peak_ram_bytes > max_peak_ram_bytes:
        reasons.append("ram-budget-exceeded")
    if ppl_degradation > 10.0:
        reasons.append("perplexity-degradation-over-10-percent")
    fitness = -math.inf if reasons else size_term + speed_term + kl_term + perplexity_penalty
    return FullFitness(
        fitness,
        size_term,
        speed_term,
        kl_term,
        perplexity_penalty,
        ppl_degradation,
        bool(reasons),
        tuple(reasons),
    )


INT4_128 = PrecisionSpec("int4-block128", 4, 128, "onnx-matmul-nbits")
INT4_256 = PrecisionSpec("int4-block256", 4, 256, "onnx-matmul-nbits")
INT8 = PrecisionSpec("int8-dynamic", 8, None, "onnx-dynamic-int8")
SUPPORTED_SPECS = (INT4_128, INT4_256, INT8)
SPEC_BY_LABEL = {spec.label: spec for spec in SUPPORTED_SPECS}


def pythia_weight_layout() -> tuple[str, ...]:
    paths = []
    for layer in range(12):
        prefix = f"gpt_neox.layers.{layer}"
        paths.extend(f"{prefix}.{suffix}" for _, suffix in ROLE_SUFFIXES)
    paths.append("embed_out")
    return tuple(paths)


def _operation(spec: PrecisionSpec) -> Operation:
    if spec.bits == 4:
        strength = {
            "bits": 4,
            "block_size": spec.block_size,
            "family": "blockwise",
            "symmetric": True,
        }
    else:
        strength = {"bits": 8, "family": "dynamic", "per_channel": True}
    return Operation("quant-k-bit", strength, 0, spec.backend)


def _spec(operation: Operation) -> PrecisionSpec:
    if operation.op != "quant-k-bit" or not isinstance(operation.strength, dict):
        raise ValueError("Tier 1 accepts only registered quant-k-bit operations")
    bits = int(operation.strength.get("bits", -1))
    block_size = operation.strength.get("block_size")
    for spec in SUPPORTED_SPECS:
        if (
            bits == spec.bits
            and block_size == spec.block_size
            and operation.backend == spec.backend
        ):
            return spec
    raise ValueError(
        f"Tier 1 operation has no proven runtime capability: bits={bits}, "
        f"block_size={block_size}, backend={operation.backend}"
    )


def build_schedule(assignments: dict[str, PrecisionSpec]) -> Schedule:
    layout = pythia_weight_layout()
    if set(assignments) != set(layout):
        missing = sorted(set(layout) - set(assignments))
        extra = sorted(set(assignments) - set(layout))
        raise ValueError(f"Tier 1 assignments do not cover the weight layout: missing={missing}, extra={extra}")
    if any(spec not in SUPPORTED_SPECS for spec in assignments.values()):
        raise ValueError("Tier 1 assignment uses an unsupported precision")
    return Schedule(
        schema_version=1,
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        tokenizer_revision=MODEL_REVISION,
        target_runtime="onnxruntime-cpu",
        blocks=tuple(BlockRecord(path, (_operation(assignments[path]),)) for path in layout),
    )


def schedule_assignments(schedule: Schedule) -> dict[str, PrecisionSpec]:
    expected = pythia_weight_layout()
    if (
        schedule.model_id != MODEL_ID
        or schedule.model_revision != MODEL_REVISION
        or schedule.tokenizer_revision != MODEL_REVISION
        or schedule.target_runtime != "onnxruntime-cpu"
    ):
        raise ValueError("Tier 1 schedule identity is not pinned")
    if {block.path for block in schedule.blocks} != set(expected):
        raise ValueError("Tier 1 schedule does not cover exactly 49 weight targets")
    assignments = {}
    for path in expected:
        operations = schedule.block(path).operations
        if len(operations) != 1:
            raise ValueError(f"Tier 1 weight target must contain one operation: {path}")
        assignments[path] = _spec(operations[0])
    return assignments


def node_target_path(node_name: str) -> str:
    if "/embed_out/MatMul" in node_name:
        return "embed_out"
    match = LAYER_NODE_PATTERN.search(node_name)
    if match is None:
        raise ValueError(f"ONNX weight node has no Tier 1 layer target: {node_name}")
    for suffix, role in ROLE_SUFFIXES:
        if node_name.endswith(suffix):
            return f"gpt_neox.layers.{int(match.group(1))}.{role}"
    raise ValueError(f"ONNX weight node has no Tier 1 role target: {node_name}")


def schedule_to_node_specs(
    schedule: Schedule,
    weight_node_names: list[str],
) -> dict[str, PrecisionSpec]:
    assignments = schedule_assignments(schedule)
    mapping = {name: assignments[node_target_path(name)] for name in weight_node_names}
    if set(mapping.values()) - set(SUPPORTED_SPECS):
        raise ValueError("Tier 1 mapping contains an unsupported precision")
    covered = {node_target_path(name) for name in weight_node_names}
    if covered != set(pythia_weight_layout()):
        raise ValueError("ONNX graph does not cover every Tier 1 weight target")
    return mapping


def seeded_schedules() -> tuple[Schedule, ...]:
    layout = pythia_weight_layout()
    seeds = [
        build_schedule({path: INT4_128 for path in layout}),
        build_schedule({path: INT4_256 for path in layout}),
    ]
    layer8 = [path for path in layout if path.startswith("gpt_neox.layers.8.")]
    for protected in layer8:
        assignments = {path: INT4_256 for path in layout}
        assignments[protected] = INT8
        seeds.append(build_schedule(assignments))
    for protected in ("embed_out", *layer8):
        assignments = {path: INT4_128 for path in layout}
        assignments[protected] = INT8
        seeds.append(build_schedule(assignments))
    return tuple(seeds)


def replace_assignment(schedule: Schedule, path: str, spec: PrecisionSpec) -> Schedule:
    assignments = schedule_assignments(schedule)
    if path not in assignments:
        raise ValueError(f"Tier 1 mutation target is unknown: {path}")
    assignments[path] = spec
    return build_schedule(assignments)


def mutate_random(schedule: Schedule, rng: random.Random) -> Schedule:
    assignments = schedule_assignments(schedule)
    path = rng.choice(tuple(assignments))
    choices = [spec for spec in SUPPORTED_SPECS if spec != assignments[path]]
    assignments[path] = rng.choice(choices)
    return build_schedule(assignments)
