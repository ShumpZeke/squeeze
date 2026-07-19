"""Exploratory grid runner: candidate stream -> quantize -> measure -> store.

This is the exploration path, not the canonical evidence path: results are
tagged protocol="exploratory-v1" and must never be presented as tier-gate
evidence (which requires the stabilized clean-load protocol in
squeeze.search.tier1_*). Tool execution is injected so the whole flow is
unit-testable without binaries; the default executor is subprocess.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from squeeze.candidates.gguf_adapter import (
    DEFAULT_QUANTIZE_EXE,
    UnsupportedByAdapter,
    run_quantize,
)
from squeeze.candidates.schema import CandidateConfig
from squeeze.candidates.store import ExperimentStore
from squeeze.search.tier1_gguf import parse_bench_output, parse_perplexity_output

PROTOCOL = "exploratory-v1"

ToolRunner = Callable[[list[str]], tuple[int, str, str]]


def _subprocess_runner(argv: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=3600, check=False)
    return proc.returncode, proc.stdout, proc.stderr


@dataclass(frozen=True)
class ToolPaths:
    quantize_exe: Path = DEFAULT_QUANTIZE_EXE
    perplexity_exe: Path = Path("tools/llama.cpp/b10066/bin/llama-perplexity.exe")
    bench_exe: Path = Path("tools/llama.cpp/b10066/bin/llama-bench.exe")


def measure_candidate(
    config: CandidateConfig,
    model_path: Path,
    logits_path: Path,
    tools: ToolPaths,
    run_tool: ToolRunner = _subprocess_runner,
    bench_gen_tokens: int = 64,
    bench_repetitions: int = 11,
) -> dict:
    """Measure quality (KL vs reference logits) and decode speed. Raises on tool failure."""
    threads = config.runtime.threads
    ppl_argv = [
        str(tools.perplexity_exe),
        "-m", str(model_path),
        "--kl-divergence-base", str(logits_path),
        "--kl-divergence",
        "-t", str(threads),
    ]
    code, out, err = run_tool(ppl_argv)
    if code != 0:
        raise RuntimeError(f"llama-perplexity failed ({code}): {err[-500:]}")
    quality = parse_perplexity_output(out + "\n" + err)

    bench_argv = [
        str(tools.bench_exe),
        "-m", str(model_path),
        "-p", "0",
        "-n", str(bench_gen_tokens),
        "-r", str(bench_repetitions),
        "-t", str(threads),
        "-o", "json",
    ]
    if config.runtime.kv_cache_type != "f16":
        bench_argv += [
            "-ctk", config.runtime.kv_cache_type,
            "-ctv", config.runtime.kv_cache_type,
        ]
    code, out, err = run_tool(bench_argv)
    if code != 0:
        raise RuntimeError(f"llama-bench failed ({code}): {err[-500:]}")
    speed = parse_bench_output(out)

    size_mb = model_path.stat().st_size / (1024 * 1024)
    return {
        "protocol": PROTOCOL,
        **quality,
        **speed,
        "quality_loss": quality["kl_divergence"],
        "decode_time_per_token_ms": 1000.0 / speed["decode_tok_per_s"],
        "model_size_mb": round(size_mb, 3),
    }


def run_candidates(
    configs: Iterable[CandidateConfig],
    store: ExperimentStore,
    workdir: Path,
    logits_path: Path,
    tools: ToolPaths | None = None,
    imatrix_path: Path | None = None,
    run_tool: ToolRunner = _subprocess_runner,
    keep_artifacts: bool = False,
    limit: int | None = None,
) -> dict:
    """Run each unseen candidate end to end; returns a summary of outcomes."""
    tools = tools or ToolPaths()
    workdir.mkdir(parents=True, exist_ok=True)
    summary = {"measured": 0, "failed": 0, "skipped_seen": 0, "skipped_unsupported": 0}

    for config in configs:
        if limit is not None and summary["measured"] + summary["failed"] >= limit:
            break
        if store.seen(config):
            summary["skipped_seen"] += 1
            continue
        digest = store.propose(config)
        store.mark_running(digest)

        model_path = workdir / f"{digest[:16]}.gguf"
        try:
            result = run_quantize(
                config,
                model_path,
                imatrix_path=imatrix_path if config.quantization.use_imatrix else None,
                quantize_exe=tools.quantize_exe,
            )
        except UnsupportedByAdapter as error:
            store.record_failure(digest, f"unsupported-by-adapter: {error}")
            summary["skipped_unsupported"] += 1
            continue
        if result.returncode != 0 or result.output_sha256 is None:
            store.record_failure(
                digest, f"quantize-failed ({result.returncode}): {result.stderr_tail[-300:]}"
            )
            summary["failed"] += 1
            continue

        try:
            metrics = measure_candidate(
                config, model_path, logits_path, tools, run_tool=run_tool
            )
        except (RuntimeError, ValueError) as error:
            store.record_failure(digest, f"measure-failed: {error}")
            summary["failed"] += 1
            continue
        finally:
            if not keep_artifacts and model_path.exists():
                model_path.unlink()

        store.record_measurement(
            digest,
            metrics,
            artifact_path=str(model_path) if keep_artifacts else None,
            artifact_sha256=result.output_sha256,
        )
        summary["measured"] += 1

    return summary
