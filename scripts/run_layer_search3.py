"""Per-layer search batch 3: merge batch-2 winners to dominate the uniform ladder.

Batch-2 facts on Q4_K_M+imatrix base: qkv-q6k is the best single move
(KL 0.0985, +2.6MB); ffn_up-q5k stacks well (qkv-q5k+ffn_up hit dPPL 6.58%);
late ffn upgrades stack (qkv-q6k+late-ffn KL 0.0946). Targets:
DOMINATE Q5_K_M+imatrix (116.5MB / KL 0.091711 / dPPL 5.598%) and extend
the small end below 95MB.

Usage: .venv\\Scripts\\python.exe scripts\\run_layer_search3.py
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

    def q4_qkv6(extra=None):
        s = _apply(q4, all_b, ("attn_qkv",), "q6_k")
        return extra(s) if extra else s

    probes = [
        # Main assault on Q5_K_M+imatrix.
        ("qkv6+ffnup5",
         q4_qkv6(lambda s: _apply(s, all_b, ("ffn_up",), "q5_k"))),
        ("qkv6+ffnup5+late-ffndown5",
         q4_qkv6(lambda s: _apply(_apply(s, all_b, ("ffn_up",), "q5_k"), late, ("ffn_down",), "q5_k"))),
        ("qkv6+late-all5",
         q4_qkv6(lambda s: _apply(s, late, ("ffn_up", "ffn_down", "attn_output"), "q5_k"))),
        # Dose-response top end: does attention sensitivity saturate at q6_k?
        ("qkv8", _apply(q4, all_b, ("attn_qkv",), "q8_0")),
        # Quality-max variant: qkv6 + ffn_up5 + attn_output5.
        ("qkv6+ffnup5+attnout5",
         q4_qkv6(lambda s: _apply(_apply(s, all_b, ("ffn_up",), "q5_k"), all_b, ("attn_output",), "q5_k"))),
        # Small end: refine the 92-96MB region.
        ("q3km+qkv6+ffnup4",
         _apply(_apply(q3, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q4_k")),
        ("q3km+qkv5+late-all4",
         _apply(_apply(q3, all_b, ("attn_qkv",), "q5_k"), late, ("ffn_up", "ffn_down", "attn_output"), "q4_k")),
        # Reallocation at the new optimum: qkv6 funded by early-ffn q3_k.
        ("qkv6+early-ffn3",
         q4_qkv6(lambda s: _apply(s, range(0, 4), ("ffn_up", "ffn_down"), "q3_k"))),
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
        configs, store, workdir=WORKDIR, logits_path=LOGITS,
        tools=tools, imatrix_path=IMATRIX,
    )
    print(json.dumps(summary))
    print("batch-3 results (dominate Q5_K_M+im: 116.5MB / KL 0.091711 / dPPL 5.598%):")
    for digest, name in labels.items():
        record = store.get(digest)
        if record is None or record.metrics is None:
            print(f"  {name:28s} {record.failure_reason if record else 'missing'}")
            continue
        m = record.metrics
        beats = m["quality_loss"] < 0.091711 and m["model_size_mb"] < 116.5
        print(
            f"  {name:28s} size={m['model_size_mb']:7.1f}MB"
            f" KL={m['quality_loss']:.6f}"
            f" dPPL={m['perplexity_degradation_percent']:7.3f}%"
            f" decode={m['decode_tok_per_s']:.1f} tok/s"
            f"{'  <-- DOMINATES uniform ladder' if beats else ''}"
        )
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
