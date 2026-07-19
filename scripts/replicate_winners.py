"""Replicate the four ladder-dominating schedules: rebuild artifacts and
re-measure quality + decode three times each, reporting per-session spread.

Purpose: exploratory-protocol replication before proposing canonical runs.
Quality (KL) should be bit-stable; decode spread reveals which speed samples
were transients (the qkv6+ffnup5 291 tok/s anomaly).

Usage: .venv\\Scripts\\python.exe scripts\\replicate_winners.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from squeeze.candidates.layer_schedule import LayerSchedule
from squeeze.candidates.gguf_adapter import run_quantize
from squeeze.candidates.runner import ToolPaths, measure_candidate

SOURCE_MODEL = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16.gguf"
LOGITS = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16-logits.bin"
IMATRIX = PROJECT_ROOT / "artifacts/search/tier1-joint/diagnostic-smoke/imatrix.gguf"
WORKDIR = PROJECT_ROOT / "artifacts/candidates/work"
BIN = PROJECT_ROOT / "tools/llama.cpp/b10066/bin"
OUT_PATH = PROJECT_ROOT / "artifacts/candidates/replication-winners.json"

BLOCKS = 12
SESSIONS = 3


def _apply(schedule, blocks, classes, qtype):
    for block in blocks:
        for tensor_class in classes:
            schedule = schedule.with_assignment(block, tensor_class, qtype)
    return schedule


def winners():
    q4 = LayerSchedule(base_type="Q4_K_M", block_count=BLOCKS)
    q3 = LayerSchedule(base_type="Q3_K_M", block_count=BLOCKS)
    all_b = range(BLOCKS)
    return [
        ("qkv6+ffnup5",
         _apply(_apply(q4, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q5_k")),
        ("qkv6+ffnup5+attnout5",
         _apply(_apply(_apply(q4, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q5_k"),
                all_b, ("attn_output",), "q5_k")),
        ("qkv8", _apply(q4, all_b, ("attn_qkv",), "q8_0")),
        ("q3km+qkv6+ffnup4",
         _apply(_apply(q3, all_b, ("attn_qkv",), "q6_k"), all_b, ("ffn_up",), "q4_k")),
    ]


def main() -> int:
    tools = ToolPaths(
        quantize_exe=BIN / "llama-quantize.exe",
        perplexity_exe=BIN / "llama-perplexity.exe",
        bench_exe=BIN / "llama-bench.exe",
    )
    WORKDIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, schedule in winners():
        config = schedule.to_candidate(str(SOURCE_MODEL))
        model_path = WORKDIR / f"replicate-{config.content_hash()[:12]}.gguf"
        result = run_quantize(config, model_path, imatrix_path=IMATRIX,
                              quantize_exe=tools.quantize_exe)
        if result.returncode != 0:
            report[name] = {"error": result.stderr_tail[-300:]}
            continue
        sessions = []
        for _ in range(SESSIONS):
            metrics = measure_candidate(config, model_path, LOGITS, tools)
            sessions.append({
                "kl": metrics["kl_divergence"],
                "dppl_percent": metrics["perplexity_degradation_percent"],
                "decode_tok_per_s": metrics["decode_tok_per_s"],
            })
        decodes = sorted(s["decode_tok_per_s"] for s in sessions)
        report[name] = {
            "config_hash": config.content_hash(),
            "artifact_sha256": result.output_sha256,
            "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 3),
            "sessions": sessions,
            "kl_stable": len({round(s["kl"], 9) for s in sessions}) == 1,
            "decode_spread_percent": round(
                100 * (decodes[-1] - decodes[0]) / decodes[0], 3
            ),
        }
        model_path.unlink(missing_ok=True)
        print(f"{name}: {json.dumps(report[name]['sessions'])}")
    OUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"written: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
