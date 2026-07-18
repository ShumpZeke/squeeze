from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

from squeeze.eval.metrics import symmetric_relative_drift


METRICS = ("perplexity", "kl_divergence", "tok_per_s", "peak_ram_bytes")
IDENTITY_FIELDS = (
    "device",
    "model_fingerprint",
    "protocol_fingerprint",
    "probe_sha256",
    "wikitext_sha256",
)


def verify_tier0_report(report: dict[str, Any], *, max_relative_drift: float) -> dict[str, Any]:
    if report.get("schema_version") != 1 or report.get("tier") != 0:
        raise ValueError("Expected a Tier 0 report with schema version 1")
    if not 0.0 <= max_relative_drift < 1.0:
        raise ValueError("Maximum relative drift must be in [0, 1)")

    runs = report.get("runs")
    if not isinstance(runs, list) or len(runs) < 2:
        raise ValueError("Tier 0 verification requires at least two complete runs")

    reference = runs[0]
    for field in IDENTITY_FIELDS:
        expected = reference.get(field)
        if not expected:
            raise ValueError(f"Run identity field is missing: {field}")
        if any(run.get(field) != expected for run in runs[1:]):
            raise ValueError(f"Runs use different {field} values")
    if reference["device"] != "cpu":
        raise ValueError("Tier 0 runs must be CPU-only")

    drifts: dict[str, float] = {}
    for metric in METRICS:
        values = []
        for run in runs:
            value = run.get("metrics", {}).get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"Metric is missing or non-finite: {metric}")
            if float(value) < 0.0:
                raise ValueError(f"Metric cannot be negative: {metric}")
            values.append(float(value))
        drifts[metric] = max(
            symmetric_relative_drift(first, second) for first, second in combinations(values, 2)
        )

    return {
        "passed": all(drift <= max_relative_drift for drift in drifts.values()),
        "max_relative_drift": max_relative_drift,
        "metric_relative_drifts": drifts,
        "run_count": len(runs),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Tier 0 repeatability")
    parser.add_argument("report", type=Path)
    parser.add_argument("--max-relative-drift", type=float, default=0.02)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    receipt = verify_tier0_report(report, max_relative_drift=args.max_relative_drift)
    for metric, drift in receipt["metric_relative_drifts"].items():
        print(f"{metric}: {drift:.6%} relative drift")
    print("Tier 0 repeatability passed." if receipt["passed"] else "Tier 0 repeatability failed.")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
