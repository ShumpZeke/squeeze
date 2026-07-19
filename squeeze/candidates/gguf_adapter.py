"""GGUF transformation adapter: CandidateConfig -> llama-quantize invocation.

The argv builder is a pure function so the exact command line is testable
and reproducible; execution is a thin subprocess wrapper that content-hashes
the produced artifact. Only fields llama-quantize b10066 can express are
consumed here; structure fields beyond removed_layers (head removal,
low-rank, MLP reduction) belong to other adapters and are rejected loudly
rather than silently ignored.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from squeeze.candidates.schema import CandidateConfig

DEFAULT_QUANTIZE_EXE = Path("tools/llama.cpp/b10066/bin/llama-quantize.exe")


class UnsupportedByAdapter(ValueError):
    """The candidate requires a transformation this adapter cannot express."""


def build_quantize_argv(
    config: CandidateConfig,
    output_path: str | Path,
    imatrix_path: str | Path | None = None,
    quantize_exe: str | Path = DEFAULT_QUANTIZE_EXE,
) -> list[str]:
    errors = config.validate()
    if errors:
        raise ValueError(f"invalid candidate: {errors}")

    s = config.structure
    unsupported = []
    if s.removed_heads:
        unsupported.append("removed_heads")
    if s.mlp_reduction != 0.0:
        unsupported.append("mlp_reduction")
    if s.low_rank_ratio != 1.0:
        unsupported.append("low_rank_ratio")
    if unsupported:
        raise UnsupportedByAdapter(
            f"llama-quantize cannot express: {', '.join(unsupported)}"
        )

    q = config.quantization
    if q.use_imatrix and imatrix_path is None:
        raise ValueError("use_imatrix is set but no imatrix_path was provided")

    argv = [str(quantize_exe)]
    if q.use_imatrix:
        argv += ["--imatrix", str(imatrix_path)]
    if q.token_embedding_type is not None:
        argv += ["--token-embedding-type", q.token_embedding_type]
    if q.output_tensor_type is not None:
        argv += ["--output-tensor-type", q.output_tensor_type]
    for pattern, qtype in q.per_tensor_overrides:
        argv += ["--tensor-type", f"{pattern}={qtype}"]
    if s.removed_layers:
        argv += ["--prune-layers", ",".join(str(v) for v in sorted(s.removed_layers))]
    argv += [str(config.source_model), str(output_path), q.default_type]
    argv += [str(config.runtime.threads)]
    return argv


@dataclass(frozen=True)
class QuantizeResult:
    argv: tuple[str, ...]
    returncode: int
    output_path: str
    output_bytes: int | None
    output_sha256: str | None
    stderr_tail: str


def run_quantize(
    config: CandidateConfig,
    output_path: str | Path,
    imatrix_path: str | Path | None = None,
    quantize_exe: str | Path = DEFAULT_QUANTIZE_EXE,
    timeout_s: int = 1800,
) -> QuantizeResult:
    argv = build_quantize_argv(config, output_path, imatrix_path, quantize_exe)
    proc = subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    out = Path(output_path)
    if proc.returncode == 0 and out.is_file():
        data = out.read_bytes()
        size, digest = len(data), hashlib.sha256(data).hexdigest()
    else:
        size, digest = None, None
    return QuantizeResult(
        argv=tuple(argv),
        returncode=proc.returncode,
        output_path=str(out),
        output_bytes=size,
        output_sha256=digest,
        stderr_tail=proc.stderr[-2000:] if proc.stderr else "",
    )
