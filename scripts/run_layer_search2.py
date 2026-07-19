"""Per-layer search batch 2: synthesis of batch-1 sensitivity findings.

Batch-1 facts (all ~zero size cost on Q4_K_M+imatrix base, dPPL 15.59%):
attn_qkv->q5_k dominates (7.80%); block sensitivity is late>mid>early
(9.21/13.73/16.57%); ffn_up mild; attn_output downgrade bad. This batch
combines and dose-tests those, and transfers the finding down-ladder.
Target: beat uniform Q5_K_M+imatrix (116.5MB / dPPL 5.598%) on both axes.

Usage: .venv\\Scripts\\python.exe scripts\\run_layer_search2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from squeeze.candidates.layer_schedule import TENSOR_CLASSES, LayerSchedule
from squeeze.candidates.runner import ToolPaths, run_candidates
from squeeze.candidates.store import ExperimentStore

SOURCE_MODEL = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16.gguf"
LOGITS = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16-logits.bin"
IMATRIX = PROJECT_ROOT / "artifacts/search/tier1-joint/diagnostic-smoke/imatrix.gguf"
DB_PATH = PROJECT_ROOT / "artifacts/candidates/experiments.sqlite3"
WORKDIR = PROJECT_ROOT / "artifacts/candidates/work"
BIN = PROJECT_ROOT / "tools/llama.cpp/b10066/bin"

BLOCKS = 12


def _apply(schedule: LayerSchedule, blocks, classes, qtype: str) -> LayerSchedule:
    for block in blocks:
        for tensor_class in classes:
            schedule = schedule.with_assignment(block, tensor_class, qtype)
    return schedule


def build_probes() -> list[tuple[str, LayerSchedule]]:
    q4 = LayerSchedule(base_type="Q4_K_M", block_count=BLOCKS)
    q3 = LayerSchedule(base_type="Q3_K_M", block_count=BLOCKS)
    all_b = range(BLOCKS)
    late = range(8, 12)

    probes = [
        # Synthesis: the two batch-1 winners combined.
        ("qkv-q5k+late-all-q5k",
         _apply(_apply(q4, all_b, ("attn_qkv",), "q5_k"), late, TENSOR_CLASSES, "q5_k")),
        # Dose-response upward on the winning class.
        ("qkv-q6k", _apply(q4, all_b, ("attn_qkv",), "q6_k")),
        # Winner + second-best class.
        ("qkv-q5k+ffn_up-q5k",
         _apply(_apply(q4, all_b, ("attn_qkv",), "q5_k"), all_b, ("ffn_up",), "q5_k")),
        # Localization: is the qkv effect concentrated late?
        ("qkv-q5k-late-only", _apply(q4, late, ("attn_qkv",), "q5_k")),
        # Aggressive synthesis: qkv q6_k everywhere + late ffn q5_k.
        ("qkv-q6k+late-ffn-q5k",
         _apply(_apply(q4, all_b, ("attn_qkv",), "q6_k"), late, ("ffn_up", "ffn_down"), "q5_k")),
        # Transfer down-ladder: cheap base + protected qkv.
        ("q3km-base+qkv-q5k", _apply(q3, all_b, ("attn_qkv",), "q5_k")),
        ("q3km-base+qkv-q6k", _apply(q3, all_b, ("attn_qkv",), "q6_k")),
        # Reallocation: qkv up, early ffn down one step.
        ("qkv-q5k+early-ffn-q3k",
         _apply(_apply(q4, all_b, ("attn_qkv",), "q5_k"), range(0, 4), ("ffn_up", "ffn_down"), "q3_k")),
    ]
    for name, schedule in probes:
        errors = schedule.validate()
        if errors:
            raise ValueError(f"{name}: {errors}")
    return probes


def main() -> int:
    store = ExperimentStore(DB_PATH)
    tools = ToolPaths(
        quantize_exe=BIN / "llama-quantize.exe",
        perplexity_exe=BIN / "llama-perplexity.exe",
        bench_exe=BIN / "llama-bench.exe",
    )
    probes = build_probes()
    configs = [schedule.to_candidate(str(SOURCE_MODEL)) for _, schedule in probes]
    labels = {c.content_hash(): name for (name, _), c in zip(probes, configs)}
    summary = run_candidates(
        configs,
        store,
        workdir=WORKDIR,
        logits_path=LOGITS,
        tools=tools,
        imatrix_path=IMATRIX,
    )
    print(json.dumps(summary))
    print("batch-2 results (target: beat Q5_K_M+im 116.5MB/dPPL 5.598%):")
    for digest, name in labels.items():
        record = store.get(digest)
        if record is None or record.metrics is None:
            print(f"  {name:28s} {record.failure_reason if record else 'missing'}")
            continue
        m = record.metrics
        print(
            f"  {name:28s} size={m['model_size_mb']:7.1f}MB"
            f" KL={m['quality_loss']:.6f}"
            f" dPPL={m['perplexity_degradation_percent']:7.3f}%"
            f" decode={m['decode_tok_per_s']:.1f} tok/s"
        )
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
