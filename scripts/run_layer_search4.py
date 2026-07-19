"""Per-layer search batch 4: transfer the winning pattern across rungs + ablation.

The discovered law (qkv up 2 steps, ffn_up up 1 beats the next uniform rung)
is tested at the Q5->Q6 rung and the Q2/Q3 small end, extended with the
output-tensor upgrade, and ablated (winner without imatrix) per the
ablation requirement for any promising mechanism.

Usage: .venv\\Scripts\\python.exe scripts\\run_layer_search4.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataclasses import replace

from squeeze.candidates.layer_schedule import LayerSchedule
from squeeze.candidates.runner import ToolPaths, run_candidates
from squeeze.candidates.store import ExperimentStore

SOURCE_MODEL = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16.gguf"
LOGITS = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16-logits.bin"
IMATRIX = PROJECT_ROOT / "artifacts/search/tier1-joint/diagnostic-smoke/imatrix.gguf"
DB_PATH = PROJECT_ROOT / "artifacts/candidates/experiments.sqlite3"
WORKDIR = PROJECT_ROOT / "artifacts/candidates/work"
BIN = PROJECT_ROOT / "tools/llama.cpp/b10066/bin"

BLOCKS = 12


def _apply(schedule, blocks, classes, qtype):
    for block in blocks:
        for tensor_class in classes:
            schedule = schedule.with_assignment(block, tensor_class, qtype)
    return schedule


def build_probes():
    all_b = range(BLOCKS)
    late = range(8, 12)
    q5 = LayerSchedule(base_type="Q5_K_M", block_count=BLOCKS)
    q4 = LayerSchedule(base_type="Q4_K_M", block_count=BLOCKS)
    q3 = LayerSchedule(base_type="Q3_K_M", block_count=BLOCKS)
    q2 = LayerSchedule(base_type="Q2_K", block_count=BLOCKS)

    winner = _apply(_apply(q4, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q5_k")

    probes = [
        # Transfer up: attack uniform Q6_K+im (129.1MB / KL 0.069858).
        ("q5km+qkv8+ffnup6",
         _apply(_apply(q5, all_b, ("attn_qkv",), "q8_0"), all_b, ("ffn_up",), "q6_k"),
         {}),
        # Winner + output upgrade (competes at the Q6 rung from below).
        ("winner+out-q8", winner, {"output_tensor_type": "q8_0"}),
        # Complete the ffn on the winner.
        ("winner+ffndown5", _apply(winner, all_b, ("ffn_down",), "q5_k"), {}),
        # Small end: push 99MB point down.
        ("q3km+qkv6+ffnup4+late-ffndown4",
         _apply(_apply(_apply(q3, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q4_k"),
                late, ("ffn_down",), "q4_k"),
         {}),
        # Rescue probe at the collapsed Q2 rung.
        ("q2k+qkv5+ffnup4",
         _apply(_apply(q2, all_b, ("attn_qkv",), "q5_k"), all_b, ("ffn_up",), "q4_k"),
         {}),
        # Ablation: the winner without imatrix (isolate imatrix contribution).
        ("winner-no-imatrix", replace(winner, use_imatrix=False), {}),
    ]
    for name, schedule, _ in probes:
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
    configs = [
        schedule.to_candidate(str(SOURCE_MODEL), **extra)
        for _, schedule, extra in probes
    ]
    labels = {c.content_hash(): name for (name, _, _), c in zip(probes, configs)}
    summary = run_candidates(
        configs, store, workdir=WORKDIR, logits_path=LOGITS,
        tools=tools, imatrix_path=IMATRIX,
    )
    print(json.dumps(summary))
    print("batch-4 (anchors: Q6_K+im 129.1MB/KL0.0699; winner 110.7MB/KL0.0853; q3km-combo 99.0MB/KL0.1188):")
    for digest, name in labels.items():
        record = store.get(digest)
        if record is None or record.metrics is None:
            print(f"  {name:34s} {record.failure_reason if record else 'missing'}")
            continue
        m = record.metrics
        print(
            f"  {name:34s} size={m['model_size_mb']:7.1f}MB"
            f" KL={m['quality_loss']:.6f}"
            f" dPPL={m['perplexity_degradation_percent']:7.3f}%"
            f" decode={m['decode_tok_per_s']:.1f} tok/s"
        )
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
