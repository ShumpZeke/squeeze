"""Run a batch of the standard candidate grid through the exploratory runner.

Usage:
    .venv\\Scripts\\python.exe scripts\\run_candidate_grid.py --limit 8

Results land in artifacts/candidates/experiments.sqlite3; artifacts are
deleted after measurement (only receipts kept). Protocol is exploratory-v1:
relative ranking under ambient load, not canonical tier evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from squeeze.candidates.grid import standard_grid
from squeeze.candidates.runner import ToolPaths, run_candidates
from squeeze.candidates.store import ExperimentStore

SOURCE_MODEL = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16.gguf"
LOGITS = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16-logits.bin"
IMATRIX = PROJECT_ROOT / "artifacts/search/tier1-joint/diagnostic-smoke/imatrix.gguf"
DB_PATH = PROJECT_ROOT / "artifacts/candidates/experiments.sqlite3"
WORKDIR = PROJECT_ROOT / "artifacts/candidates/work"
BIN = PROJECT_ROOT / "tools/llama.cpp/b10066/bin"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-imatrix", action="store_true")
    args = parser.parse_args()

    for path in (SOURCE_MODEL, LOGITS):
        if not path.is_file():
            print(f"missing artifact: {path}")
            return 1
    imatrix = None if args.no_imatrix else IMATRIX
    if imatrix is not None and not imatrix.is_file():
        print(f"missing imatrix: {imatrix}; rerun with --no-imatrix or regenerate")
        return 1

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    store = ExperimentStore(DB_PATH)
    tools = ToolPaths(
        quantize_exe=BIN / "llama-quantize.exe",
        perplexity_exe=BIN / "llama-perplexity.exe",
        bench_exe=BIN / "llama-bench.exe",
    )
    configs = standard_grid(
        str(SOURCE_MODEL), with_imatrix=imatrix is not None
    )
    summary = run_candidates(
        configs,
        store,
        workdir=WORKDIR,
        logits_path=LOGITS,
        tools=tools,
        imatrix_path=imatrix,
        limit=args.limit,
    )
    print(json.dumps(summary))

    frontier = store.pareto_frontier(
        ("quality_loss", "model_size_mb", "decode_time_per_token_ms")
    )
    print(f"pareto frontier ({len(frontier)} candidates):")
    for record in sorted(frontier, key=lambda r: r.metrics["model_size_mb"]):
        q = record.config.quantization
        label = q.default_type
        if q.token_embedding_type:
            label += f"+emb:{q.token_embedding_type}"
        if q.output_tensor_type:
            label += f"+out:{q.output_tensor_type}"
        if q.use_imatrix:
            label += "+imatrix"
        if record.config.runtime.kv_cache_type != "f16":
            label += f"+kv:{record.config.runtime.kv_cache_type}"
        m = record.metrics
        print(
            f"  {label:28s} size={m['model_size_mb']:8.1f}MB"
            f" KL={m['quality_loss']:.6f}"
            f" dPPL={m['perplexity_degradation_percent']:7.3f}%"
            f" decode={m['decode_tok_per_s']:.1f} tok/s"
        )
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
