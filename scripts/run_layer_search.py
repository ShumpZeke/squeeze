"""First per-layer schedule search batch: structured sensitivity probes.

Base is Q4_K_M+imatrix. Eight schedules answer two questions with one batch:
WHERE do extra bits pay (early/mid/late block bands at Q5_K_M) and WHICH
tensor class carries sensitivity (each class upgraded across all blocks,
plus one downgrade probe for free savings). Anchors for judgment:
Q4_K_M+imatrix 104.8MB/KL 0.1708 and Q5_K_M+imatrix 116.5MB/KL 0.0917.

Usage: .venv\\Scripts\\python.exe scripts\\run_layer_search.py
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
BASE = "Q4_K_M"


def _band(schedule: LayerSchedule, blocks: range, qtype: str) -> LayerSchedule:
    for block in blocks:
        for tensor_class in TENSOR_CLASSES:
            schedule = schedule.with_assignment(block, tensor_class, qtype)
    return schedule


def _class(schedule: LayerSchedule, tensor_class: str, qtype: str) -> LayerSchedule:
    for block in range(BLOCKS):
        schedule = schedule.with_assignment(block, tensor_class, qtype)
    return schedule


def build_probes() -> list[tuple[str, LayerSchedule]]:
    base = LayerSchedule(base_type=BASE, block_count=BLOCKS)
    probes = [
        ("early03-q5k", _band(base, range(0, 4), "q5_k")),
        ("mid47-q5k", _band(base, range(4, 8), "q5_k")),
        ("late811-q5k", _band(base, range(8, 12), "q5_k")),
        ("ffn_down-q5k", _class(base, "ffn_down", "q5_k")),
        ("ffn_up-q5k", _class(base, "ffn_up", "q5_k")),
        ("attn_qkv-q5k", _class(base, "attn_qkv", "q5_k")),
        ("attn_output-q5k", _class(base, "attn_output", "q5_k")),
        ("attn_output-q3k-downgrade", _class(base, "attn_output", "q3_k")),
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
    configs = [
        schedule.to_candidate(str(SOURCE_MODEL)) for _, schedule in probes
    ]
    labels = {
        config.content_hash(): name
        for (name, _), config in zip(probes, configs)
    }
    summary = run_candidates(
        configs,
        store,
        workdir=WORKDIR,
        logits_path=LOGITS,
        tools=tools,
        imatrix_path=IMATRIX,
    )
    print(json.dumps(summary))
    print("probe results (anchors: Q4_K_M+im 104.8MB/KL0.1708, Q5_K_M+im 116.5MB/KL0.0917):")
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
