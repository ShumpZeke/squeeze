"""Per-layer search batch 5: combine best moves at each rung.

Combines the ffn_down refinement and output=q8_0 upgrade with the winning
qkv/ffn_up pattern at three rungs, and pushes the Q2 rescue one step.

Usage: .venv\\Scripts\\python.exe scripts\\run_layer_search5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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
    q5 = LayerSchedule(base_type="Q5_K_M", block_count=BLOCKS)
    q4 = LayerSchedule(base_type="Q4_K_M", block_count=BLOCKS)
    q3 = LayerSchedule(base_type="Q3_K_M", block_count=BLOCKS)
    q2 = LayerSchedule(base_type="Q2_K", block_count=BLOCKS)

    best_q4 = _apply(
        _apply(_apply(q4, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q5_k"),
        all_b, ("ffn_down",), "q5_k",
    )
    top_q5 = _apply(_apply(q5, all_b, ("attn_qkv",), "q8_0"), all_b, ("ffn_up",), "q6_k")
    small_q3 = _apply(_apply(q3, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q4_k")

    probes = [
        ("bestq4+out8", best_q4, {"output_tensor_type": "q8_0"}),
        ("topq5+out8", top_q5, {"output_tensor_type": "q8_0"}),
        ("smallq3+out8", small_q3, {"output_tensor_type": "q8_0"}),
        ("q2k+qkv6+ffnup5",
         _apply(_apply(q2, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q5_k"), {}),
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
    print("batch-5 (anchors: winner+ffndown5 110.6/0.0822; winner+out8 119.7/0.0549; topq5 126.4/0.0540; Q8_0 166.5/0.0149):")
    for digest, name in labels.items():
        record = store.get(digest)
        if record is None or record.metrics is None:
            print(f"  {name:22s} {record.failure_reason if record else 'missing'}")
            continue
        m = record.metrics
        print(
            f"  {name:22s} size={m['model_size_mb']:7.1f}MB"
            f" KL={m['quality_loss']:.6f}"
            f" dPPL={m['perplexity_degradation_percent']:7.3f}%"
            f" decode={m['decode_tok_per_s']:.1f} tok/s"
        )
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
