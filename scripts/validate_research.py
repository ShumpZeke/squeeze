from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "research" / "REPORT.md"

PASS_HEADINGS = [
    "## Pass A - Compression atoms",
    "## Pass B - Direct competitors",
    "## Pass C - Search-loop precedents",
    "## Pass D - Cheap-hardware ground truth",
    "## Pass E - Gap synthesis",
]

REQUIRED_TERMS = [
    "GPTQ",
    "AWQ",
    "HQQ",
    "NF4",
    "SparseGPT",
    "Wanda",
    "SVD-LLM",
    "QuIP#",
    "AQLM",
    "QTIP",
    "SignRoundV2",
    "ShortGPT",
    "Prune&Comp",
    "AMQ",
    "EvoPress",
    "ScaleBITS",
    "RAMP",
    "GAMMA",
    "CoopQ",
    "Unsloth Dynamic 2.0",
    "PrismML Bonsai",
    "AlphaDev",
    "FunSearch",
    "AlphaEvolve",
    "OpenEvolve",
    "CodeEvolve",
    "bitnet.cpp",
    "T-MAC",
    "imatrix",
    "Positioning statement",
    "highest-risk assumption",
]

REQUIRED_REPOSITORIES = [
    "IST-DASLab/gptq",
    "mit-han-lab/llm-awq",
    "dropbox/hqq",
    "bitsandbytes-foundation/bitsandbytes",
    "ggml-org/llama.cpp",
    "IST-DASLab/sparsegpt",
    "locuslab/wanda",
    "AIoT-MLSys-Lab/SVD-LLM",
    "Cornell-RelaxML/quip-sharp",
    "Vahe1994/AQLM",
    "Cornell-RelaxML/qtip",
    "intel/auto-round",
    "IST-DASLab/EvoPress",
    "algorithmicsuperintelligence/openevolve",
    "inter-co/science-codeevolve",
    "microsoft/BitNet",
    "microsoft/T-MAC",
    "microsoft/onnxruntime",
    "vllm-project/llm-compressor",
]

PRIMARY_SOURCE_DOMAINS = {
    "aclanthology.org",
    "arxiv.org",
    "doi.org",
    "github.com",
    "nature.com",
    "onnxruntime.ai",
    "prismml.com",
    "unsloth.ai",
    "www.nature.com",
}


def fail(message: str) -> None:
    raise SystemExit(f"Research validation failed: {message}")


def query_count(section: str) -> int:
    query_block = section.split("### Queries actually run", maxsplit=1)
    if len(query_block) != 2:
        return 0
    before_next_heading = re.split(r"\n### ", query_block[1], maxsplit=1)[0]
    return len(re.findall(r"(?m)^\d+\. \`.+\`$", before_next_heading))


def main() -> None:
    if not REPORT.is_file():
        fail(f"missing {REPORT.relative_to(ROOT)}")

    text = REPORT.read_text(encoding="utf-8")

    positions = []
    for heading in PASS_HEADINGS:
        position = text.find(heading)
        if position < 0:
            fail(f"missing heading: {heading}")
        positions.append(position)
    if positions != sorted(positions):
        fail("passes are not in A-E order")

    for index, heading in enumerate(PASS_HEADINGS):
        start = positions[index]
        end = positions[index + 1] if index + 1 < len(positions) else len(text)
        count = query_count(text[start:end])
        if count < 3:
            fail(f"{heading} records only {count} queries; at least 3 are required")

    for term in REQUIRED_TERMS:
        if term not in text:
            fail(f"missing required research term: {term}")

    corrections = [
        "QuIP# explicitly includes fine-tuning",
        "Vision Transformers, not LLMs",
        "candidate gap “nobody jointly searches techniques” is no longer defensible",
        "training-free lane",
    ]
    for correction in corrections:
        if correction not in text:
            fail(f"missing evidence-backed correction: {correction}")

    urls = re.findall(r"https://[^)\s]+", text)
    if len(urls) < 45:
        fail(f"only {len(urls)} source links found; expected at least 45")
    unsupported = sorted(
        {
            urlparse(url).netloc.lower()
            for url in urls
            if urlparse(url).netloc.lower() not in PRIMARY_SOURCE_DOMAINS
        }
    )
    if unsupported:
        fail(f"non-primary source domains found: {', '.join(unsupported)}")

    for repository in REQUIRED_REPOSITORIES:
        if f"github.com/{repository}" not in text:
            fail(f"missing live health evidence for {repository}")

    if "pivot to adopting" not in text or "Tier 1 kill test" not in text:
        fail("the gap synthesis lacks an explicit continue-or-pivot decision")

    print(f"Report: {REPORT.relative_to(ROOT)}")
    print(f"Passes: {len(PASS_HEADINGS)}")
    print(f"Source links: {len(urls)}")
    print(f"Repository health rows: {len(REQUIRED_REPOSITORIES)}")
    print("Research validation passed.")


if __name__ == "__main__":
    main()
