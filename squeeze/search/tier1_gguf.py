from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any

from squeeze.search.tier1 import full_fitness


_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass(frozen=True)
class GGUFSchedule:
    """A llama.cpp whole-model schedule with one explicitly protected block."""

    base_quant: str
    output_quant: str
    protected_block: int
    protected_quant: str

    def __post_init__(self) -> None:
        if self.protected_block < 0:
            raise ValueError("GGUF protected block must be nonnegative")
        if not self.is_non_uniform:
            raise ValueError("GGUF Tier 1 schedule must be non-uniform")

    @property
    def is_non_uniform(self) -> bool:
        base = self.base_quant.lower()
        return self.output_quant.lower() != base or self.protected_quant.lower() != base

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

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
            rf"^blk\.{self.protected_block}\.={self.protected_quant}",
            self.base_quant,
        )


def build_protection_schedules(*, block_count: int) -> tuple[GGUFSchedule, ...]:
    if block_count <= 0:
        raise ValueError("GGUF search requires at least one transformer block")
    return tuple(
        GGUFSchedule(
            base_quant="Q5_K_M",
            output_quant="q8_0",
            protected_block=block,
            protected_quant="q8_0",
        )
        for block in range(block_count)
    )


def _metric(output: str, label: str, pattern: str) -> float:
    match = re.search(pattern, output, flags=re.MULTILINE)
    if match is None:
        raise ValueError(f"llama-perplexity output is missing {label}")
    value = float(match.group(1))
    if not math.isfinite(value):
        raise ValueError(f"llama-perplexity {label} is not finite")
    return value


def parse_perplexity_output(output: str) -> dict[str, float]:
    perplexity = _metric(
        output,
        "candidate perplexity",
        rf"^Mean PPL\(Q\)\s*:\s*({_FLOAT})",
    )
    reference = _metric(
        output,
        "reference perplexity",
        rf"^Mean PPL\(base\)\s*:\s*({_FLOAT})",
    )
    ratio = _metric(
        output,
        "perplexity ratio",
        rf"^Mean PPL\(Q\)/PPL\(base\)\s*:\s*({_FLOAT})",
    )
    kl = _metric(output, "mean KL divergence", rf"^Mean\s+KLD:\s*({_FLOAT})")
    maximum_kl = _metric(output, "maximum KL divergence", rf"^Maximum KLD:\s*({_FLOAT})")
    same_top = _metric(output, "same-top probability", rf"^Same top p:\s*({_FLOAT})")
    if perplexity <= 0 or reference <= 0 or ratio <= 0 or kl < 0 or maximum_kl < 0:
        raise ValueError("llama-perplexity output contains an invalid metric domain")
    recomputed_ratio = perplexity / reference
    if not math.isclose(ratio, recomputed_ratio, rel_tol=2e-5, abs_tol=2e-5):
        raise ValueError("llama-perplexity ratio is inconsistent with its perplexities")
    return {
        "perplexity": perplexity,
        "reference_perplexity": reference,
        "perplexity_ratio": ratio,
        "perplexity_degradation_percent": (ratio - 1.0) * 100.0,
        "kl_divergence": kl,
        "maximum_kl_divergence": maximum_kl,
        "same_top_probability_percent": same_top,
    }


def parse_bench_output(output: str) -> dict[str, float | int]:
    try:
        records = json.loads(output)
    except json.JSONDecodeError as error:
        raise ValueError("llama-bench output is not JSON") from error
    if not isinstance(records, list):
        raise ValueError("llama-bench output must be a JSON list")
    decode = [
        item
        for item in records
        if isinstance(item, dict)
        and isinstance(item.get("n_gen"), int)
        and not isinstance(item.get("n_gen"), bool)
        and item["n_gen"] > 0
    ]
    if len(decode) != 1:
        raise ValueError("llama-bench output must contain one decode record")
    tok_per_s = decode[0].get("avg_ts")
    if (
        isinstance(tok_per_s, bool)
        or not isinstance(tok_per_s, (int, float))
        or not math.isfinite(float(tok_per_s))
        or tok_per_s <= 0
    ):
        raise ValueError("llama-bench decode throughput is invalid")
    return {
        "decode_tok_per_s": float(tok_per_s),
        "decode_tokens": decode[0]["n_gen"],
    }


def compute_candidate_fitness(**kwargs: Any) -> dict[str, Any]:
    computed = full_fitness(**kwargs)
    reason_names = {
        "runtime-invalid": "runtime-validation-failed",
        "ram-budget-exceeded": "peak-ram-budget-exceeded",
    }
    return {
        "fitness": "-inf" if computed.hard_rejected else computed.fitness,
        "size_term": computed.size_term,
        "speed_term": computed.speed_term,
        "kl_term": computed.kl_term,
        "perplexity_penalty": computed.perplexity_penalty,
        "perplexity_degradation_percent": computed.perplexity_degradation_percent,
        "hard_rejected": computed.hard_rejected,
        "rejection_reasons": [reason_names.get(reason, reason) for reason in computed.rejection_reasons],
    }
