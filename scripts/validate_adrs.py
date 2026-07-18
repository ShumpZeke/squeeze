from __future__ import annotations

from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
ADR_PATH = ROOT / "docs" / "ADR.md"


def require(text: str, label: str, *patterns: str) -> None:
    missing = [pattern for pattern in patterns if re.search(pattern, text, re.IGNORECASE) is None]
    if missing:
        joined = ", ".join(missing)
        raise AssertionError(f"{label}: missing {joined}")


def main() -> int:
    if not ADR_PATH.is_file():
        raise AssertionError(f"Missing {ADR_PATH.relative_to(ROOT)}")

    text = ADR_PATH.read_text(encoding="utf-8")

    require(
        text,
        "candidate table columns",
        r"\|\s*name\s*\|\s*category\s*\|\s*what it does\s*\|\s*last commit / health\s*\|\s*decision\s*\|\s*why\s*\|",
    )
    for candidate in (
        "OpenEvolve",
        "CodeEvolve",
        "EvoTorch",
        "PyGAD",
        "llm-compressor",
        "llama.cpp",
        "AutoGPTQ",
        "AutoAWQ",
        "HQQ",
        "bitsandbytes",
        "optimum-quanto",
        "QTIP",
        "SparseGPT",
        "Wanda",
        "ShortGPT",
        "bitnet.cpp",
        "ONNX Runtime",
        "lm-evaluation-harness",
        "llama.cpp perplexity",
    ):
        require(text, "candidate coverage", re.escape(candidate))

    require(
        text,
        "ADR-1 genome",
        r"## ADR-1.+Genome",
        r"quant-k-bit",
        r"prune-magnitude",
        r"prune-structured",
        r"lowrank-r",
        r"drop-block",
        r"keep-fp16",
        r"imatrix",
        r"Block Influence",
        r"perturb one layer",
        r"swap two layers",
        r"crossover",
        r"repair rule",
        r"alternatives considered",
    )
    require(
        text,
        "ADR-2 reward",
        r"## ADR-2.+Reward",
        r"Stage 1",
        r"128-sample",
        r"KL divergence",
        r"compression ratio",
        r"Stage 2",
        r"WikiText-2",
        r"tok/s",
        r"peak RAM",
        r"fitness = -inf",
        r"every 10 generations",
        r"held-out",
        r"alternatives considered",
    )
    require(
        text,
        "ADR-3 loop",
        r"## ADR-3.+Loop",
        r"island",
        r"migration",
        r"MAP-Elites",
        r"compression-ratio bucket",
        r"speed bucket",
        r"LM Studio",
        r"random-mutation arm",
        r"checkpoint",
        r"resume",
        r"tier ladder",
        r"alternatives considered",
    )
    require(text, "dependency trace", r"## Dependency trace", r"Phase 2 row")

    table_rows = len(re.findall(r"^\| \[?[^\n]+\|", text, re.MULTILINE))
    print(f"ADR {ADR_PATH.relative_to(ROOT)}")
    print(f"Candidate rows {table_rows}")
    print("Architecture validation passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"Architecture validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
