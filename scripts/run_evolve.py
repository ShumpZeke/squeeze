"""Run one evolutionary generation: frontier-seeded proposals -> measure -> store.

Usage: .venv\\Scripts\\python.exe scripts\\run_evolve.py [--count 6] [--seed 1729]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from squeeze.candidates.evolve import frontier_population, propose
from squeeze.candidates.runner import ToolPaths, run_candidates
from squeeze.candidates.store import ExperimentStore

SOURCE_MODEL = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16.gguf"
LOGITS = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16-logits.bin"
IMATRIX = PROJECT_ROOT / "artifacts/search/tier1-joint/diagnostic-smoke/imatrix.gguf"
DB_PATH = PROJECT_ROOT / "artifacts/candidates/experiments.sqlite3"
WORKDIR = PROJECT_ROOT / "artifacts/candidates/work"
BIN = PROJECT_ROOT / "tools/llama.cpp/b10066/bin"

BLOCKS = 12
OBJECTIVES = ("quality_loss", "model_size_mb")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()

    store = ExperimentStore(DB_PATH)
    population = frontier_population(store, BLOCKS, OBJECTIVES)
    print(f"population (frontier layer-schedules): {len(population)}")
    if not population:
        print("no expressible frontier schedules; run the seed batches first")
        return 1

    rng = random.Random(args.seed)
    proposals = propose(population, store, str(SOURCE_MODEL), rng, args.count)
    print(f"proposals: {len(proposals)}")

    tools = ToolPaths(
        quantize_exe=BIN / "llama-quantize.exe",
        perplexity_exe=BIN / "llama-perplexity.exe",
        bench_exe=BIN / "llama-bench.exe",
    )
    summary = run_candidates(
        proposals, store, workdir=WORKDIR, logits_path=LOGITS,
        tools=tools, imatrix_path=IMATRIX,
    )
    print(json.dumps(summary))

    frontier = store.pareto_frontier(OBJECTIVES)
    new_hashes = {c.content_hash() for c in proposals}
    print(f"frontier now {len(frontier)} points; new entrants marked *")
    for record in sorted(frontier, key=lambda r: r.metrics["model_size_mb"]):
        m = record.metrics
        marker = "*" if record.config_hash in new_hashes else " "
        print(
            f" {marker} size={m['model_size_mb']:7.1f}MB KL={m['quality_loss']:.6f}"
            f" hash={record.config_hash[:12]}"
        )
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
