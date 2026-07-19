"""Standard GGUF quantization grid: the first candidate generator.

Enumerates the recipes worth testing on a new source model before any
learned search runs: the uniform quant ladder with and without imatrix,
embedding/output precision variants on the mid-tier types, and KV-cache
variants. Everything is emitted as CandidateConfig data, deduped by
content hash, so the runner and store consume one uniform stream.
"""

from __future__ import annotations

from collections.abc import Iterator

from squeeze.candidates.schema import CandidateConfig, QuantizationSpec, RuntimeSpec

# Uniform ladder, highest quality to smallest.
LADDER = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q3_K_M", "Q3_K_S", "Q2_K")

# Mid-tier types where embedding/output precision mixing plausibly pays.
MIXABLE = ("Q4_K_M", "Q3_K_M", "Q2_K")

EMBEDDING_VARIANTS = ("Q8_0", "Q6_K")
OUTPUT_VARIANTS = ("Q8_0", "Q6_K")
KV_CACHE_VARIANTS = ("f16", "q8_0")


def standard_grid(
    source_model: str,
    runtime: RuntimeSpec | None = None,
    with_imatrix: bool = True,
) -> Iterator[CandidateConfig]:
    """Yield the standard grid for one source model, deduplicated."""
    runtime = runtime or RuntimeSpec()
    seen: set[str] = set()

    def emit(quant: QuantizationSpec, rt: RuntimeSpec) -> Iterator[CandidateConfig]:
        config = CandidateConfig(
            source_model=source_model, quantization=quant, runtime=rt
        )
        digest = config.content_hash()
        if digest not in seen:
            seen.add(digest)
            yield config

    imatrix_options = (False, True) if with_imatrix else (False,)

    # 1. Uniform ladder x imatrix.
    for qtype in LADDER:
        for use_imatrix in imatrix_options:
            yield from emit(
                QuantizationSpec(default_type=qtype, use_imatrix=use_imatrix), runtime
            )

    # 2. Embedding / output precision variants on mid-tier types (imatrix on
    #    when available: mixing matters most where quality is already tight).
    use_imatrix = with_imatrix
    for qtype in MIXABLE:
        for emb in EMBEDDING_VARIANTS:
            yield from emit(
                QuantizationSpec(
                    default_type=qtype, token_embedding_type=emb, use_imatrix=use_imatrix
                ),
                runtime,
            )
        for out in OUTPUT_VARIANTS:
            yield from emit(
                QuantizationSpec(
                    default_type=qtype, output_tensor_type=out, use_imatrix=use_imatrix
                ),
                runtime,
            )

    # 3. KV-cache variants on the balanced default type.
    for kv in KV_CACHE_VARIANTS:
        yield from emit(
            QuantizationSpec(default_type="Q4_K_M", use_imatrix=use_imatrix),
            RuntimeSpec(
                kv_cache_type=kv,
                gpu_layers=runtime.gpu_layers,
                batch_size=runtime.batch_size,
                context_length=runtime.context_length,
                threads=runtime.threads,
            ),
        )
