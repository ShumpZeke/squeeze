"""Universal candidate configuration: every SQUEEZE experiment as data.

A candidate is a declarative recipe (quantization + structure + runtime +
recovery) applied to a source model. Configs are immutable, canonically
serialized, and content-addressed so the experiment memory can dedupe and
trace lineage. Validation encodes the kernel-support hard-reject rule from
ADR-2: a schedule that names an op the target runtime cannot execute is
invalid before any measurement is spent on it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# llama.cpp b10066 quant types accepted by llama-quantize on this machine.
KNOWN_GGUF_QUANTS = frozenset({
    "F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1",
    "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1", "IQ4_NL", "IQ4_XS",
    "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K", "Q2_K_S",
    "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS",
})

# KV-cache types supported by llama.cpp CPU inference without flash-attn.
KNOWN_KV_CACHE_TYPES = frozenset({"f16", "q8_0", "q4_0"})

# Raw ggml TENSOR types accepted by parse_ggml_type for --tensor-type /
# --token-embedding-type / --output-tensor-type. Distinct from the model
# recipe names above (measured fact: 'Q5_K_M' is a recipe, not a tensor
# type, and llama-quantize rejects it as an override). Compared lowercase.
KNOWN_GGML_TENSOR_TYPES = frozenset({
    "f32", "f16", "bf16", "q8_0", "q6_k", "q5_k", "q5_1", "q5_0",
    "q4_k", "q4_1", "q4_0", "q3_k", "q2_k",
    "iq4_nl", "iq4_xs", "iq3_s", "iq3_xxs", "iq2_m", "iq2_s", "iq2_xs", "iq2_xxs",
})


@dataclass(frozen=True)
class QuantizationSpec:
    default_type: str = "Q4_K_M"
    token_embedding_type: str | None = None
    output_tensor_type: str | None = None
    # llama-quantize --tensor-type pattern overrides, e.g. {"attn": "Q5_K_M"}
    per_tensor_overrides: tuple[tuple[str, str], ...] = ()
    use_imatrix: bool = False


@dataclass(frozen=True)
class StructureSpec:
    removed_layers: tuple[int, ...] = ()
    removed_heads: tuple[tuple[int, int], ...] = ()  # (layer, head)
    mlp_reduction: float = 0.0       # fraction of MLP width removed, [0, 1)
    low_rank_ratio: float = 1.0      # 1.0 = no factorization, (0, 1]


@dataclass(frozen=True)
class RuntimeSpec:
    kv_cache_type: str = "f16"
    gpu_layers: int = 0
    batch_size: int = 32
    context_length: int = 512
    threads: int = 6


@dataclass(frozen=True)
class RecoverySpec:
    enabled: bool = False
    steps: int = 0


@dataclass(frozen=True)
class CandidateConfig:
    source_model: str
    quantization: QuantizationSpec = field(default_factory=QuantizationSpec)
    structure: StructureSpec = field(default_factory=StructureSpec)
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)
    recovery: RecoverySpec = field(default_factory=RecoverySpec)
    parent_hash: str | None = None

    def validate(self) -> list[str]:
        """Return all violations; empty list means the candidate is executable."""
        errors: list[str] = []
        q = self.quantization
        if q.default_type not in KNOWN_GGUF_QUANTS:
            errors.append(f"quantization.default_type: unsupported quant type {q.default_type!r}")
        for name, value in (
            ("quantization.token_embedding_type", q.token_embedding_type),
            ("quantization.output_tensor_type", q.output_tensor_type),
        ):
            if value is not None and value.lower() not in KNOWN_GGML_TENSOR_TYPES:
                errors.append(f"{name}: not a ggml tensor type {value!r}")
        for pattern, qtype in q.per_tensor_overrides:
            if not pattern:
                errors.append("quantization.per_tensor_overrides: empty pattern")
            if qtype.lower() not in KNOWN_GGML_TENSOR_TYPES:
                errors.append(
                    f"quantization.per_tensor_overrides[{pattern!r}]: not a ggml tensor type {qtype!r}"
                )
        s = self.structure
        if sorted(set(s.removed_layers)) != sorted(s.removed_layers):
            errors.append("structure.removed_layers: duplicates")
        if any(layer < 0 for layer in s.removed_layers):
            errors.append("structure.removed_layers: negative index")
        if any(layer < 0 or head < 0 for layer, head in s.removed_heads):
            errors.append("structure.removed_heads: negative index")
        if not 0.0 <= s.mlp_reduction < 1.0:
            errors.append("structure.mlp_reduction: outside [0, 1)")
        if not 0.0 < s.low_rank_ratio <= 1.0:
            errors.append("structure.low_rank_ratio: outside (0, 1]")
        r = self.runtime
        if r.kv_cache_type not in KNOWN_KV_CACHE_TYPES:
            errors.append(f"runtime.kv_cache_type: unsupported {r.kv_cache_type!r}")
        if r.gpu_layers < 0 or r.batch_size < 1 or r.context_length < 1 or r.threads < 1:
            errors.append("runtime: non-positive resource setting")
        rec = self.recovery
        if rec.enabled and rec.steps < 1:
            errors.append("recovery: enabled with steps < 1")
        if not rec.enabled and rec.steps != 0:
            errors.append("recovery: steps set while disabled")
        if not self.source_model:
            errors.append("source_model: empty")
        return errors

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CandidateConfig":
        q = dict(data["quantization"])
        q["per_tensor_overrides"] = tuple(
            (str(p), str(t)) for p, t in q.get("per_tensor_overrides", ())
        )
        s = dict(data["structure"])
        s["removed_layers"] = tuple(int(v) for v in s.get("removed_layers", ()))
        s["removed_heads"] = tuple(
            (int(layer), int(head)) for layer, head in s.get("removed_heads", ())
        )
        return cls(
            source_model=data["source_model"],
            quantization=QuantizationSpec(**q),
            structure=StructureSpec(**s),
            runtime=RuntimeSpec(**dict(data["runtime"])),
            recovery=RecoverySpec(**dict(data["recovery"])),
            parent_hash=data.get("parent_hash"),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("ascii")).hexdigest()
