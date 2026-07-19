"""Same-session head-to-head: best per-layer schedule vs uniform Q5_K_M+imatrix.

Builds both artifacts, then alternates measurement sessions A/B/A/B/A/B so
ambient drift hits both arms equally. This is the fair speed comparison the
cross-batch numbers could not give.

Usage: .venv\\Scripts\\python.exe scripts\\head_to_head.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from squeeze.candidates.layer_schedule import LayerSchedule
from squeeze.candidates.schema import CandidateConfig, QuantizationSpec
from squeeze.candidates.gguf_adapter import run_quantize
from squeeze.candidates.runner import ToolPaths, measure_candidate

SOURCE_MODEL = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16.gguf"
LOGITS = PROJECT_ROOT / "artifacts/search/tier1-gguf/reference/pythia-160m-f16-logits.bin"
IMATRIX = PROJECT_ROOT / "artifacts/search/tier1-joint/diagnostic-smoke/imatrix.gguf"
WORKDIR = PROJECT_ROOT / "artifacts/candidates/work"
BIN = PROJECT_ROOT / "tools/llama.cpp/b10066/bin"
OUT_PATH = PROJECT_ROOT / "artifacts/candidates/head-to-head.json"

SESSIONS = 3


def build_arms():
    q4 = LayerSchedule(base_type="Q4_K_M", block_count=12)
    schedule = q4
    for block in range(12):
        schedule = schedule.with_assignment(block, "attn_qkv", "q6_k")
        schedule = schedule.with_assignment(block, "ffn_up", "q5_k")
    learned = schedule.to_candidate(str(SOURCE_MODEL))
    uniform = CandidateConfig(
        source_model=str(SOURCE_MODEL),
        quantization=QuantizationSpec(default_type="Q5_K_M", use_imatrix=True),
    )
    return [("learned-qkv6+ffnup5", learned), ("uniform-Q5_K_M+im", uniform)]


def main() -> int:
    tools = ToolPaths(
        quantize_exe=BIN / "llama-quantize.exe",
        perplexity_exe=BIN / "llama-perplexity.exe",
        bench_exe=BIN / "llama-bench.exe",
    )
    WORKDIR.mkdir(parents=True, exist_ok=True)
    arms = build_arms()
    paths = {}
    report = {name: {"sessions": []} for name, _ in arms}
    for name, config in arms:
        path = WORKDIR / f"h2h-{config.content_hash()[:12]}.gguf"
        result = run_quantize(config, path, imatrix_path=IMATRIX,
                              quantize_exe=tools.quantize_exe)
        assert result.returncode == 0, (name, result.stderr_tail[-300:])
        paths[name] = path
        report[name]["model_size_mb"] = round(path.stat().st_size / (1024 * 1024), 3)
        report[name]["artifact_sha256"] = result.output_sha256

    for _ in range(SESSIONS):
        for name, config in arms:
            metrics = measure_candidate(config, paths[name], LOGITS, tools)
            report[name]["sessions"].append({
                "kl": metrics["kl_divergence"],
                "dppl_percent": metrics["perplexity_degradation_percent"],
                "decode_tok_per_s": metrics["decode_tok_per_s"],
            })

    for name, _ in arms:
        decodes = sorted(s["decode_tok_per_s"] for s in report[name]["sessions"])
        report[name]["decode_median"] = decodes[len(decodes) // 2]
        report[name]["kl"] = report[name]["sessions"][0]["kl"]
        paths[name].unlink(missing_ok=True)

    OUT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True))
    for name, data in report.items():
        print(
            f"{name:22s} size={data['model_size_mb']:7.1f}MB KL={data['kl']:.6f}"
            f" decode_median={data['decode_median']:.1f} tok/s"
            f" sessions={[round(s['decode_tok_per_s'],1) for s in data['sessions']]}"
        )
    print(f"written: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
