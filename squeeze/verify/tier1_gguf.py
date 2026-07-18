from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile
from typing import Any

from squeeze.baselines.manifest import canonical_json_bytes, validate_baseline_report
from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.search.tier1_gguf import GGUFSchedule
from squeeze.search.tier1_gguf_pipeline import (
    PROJECT_ROOT,
    _bench,
    _perplexity,
    _quantize,
    _quantize_uniform,
    load_gguf_config,
)
from squeeze.search.tier1_gguf_report import validate_tier1_gguf_report
from squeeze.search.tier1_report import validate_tier1_report


def _project_path(value: str) -> Path:
    path = (PROJECT_ROOT / value).resolve()
    try:
        path.relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise ValueError(f"GGUF verifier path escapes the project: {value}") from error
    return path


def _verify_receipt(receipt: dict[str, Any], label: str) -> Path:
    path = _project_path(receipt["path"])
    if not path.is_file():
        raise FileNotFoundError(f"GGUF verifier is missing {label}: {path}")
    if path.stat().st_size != receipt["bytes"]:
        raise ValueError(f"GGUF verifier {label} byte count changed")
    if sha256_file(path) != receipt["sha256"]:
        raise ValueError(f"GGUF verifier {label} hash changed")
    return path


def _within(recorded: float, replayed: float, tolerance: float, label: str) -> None:
    if not math.isclose(recorded, replayed, rel_tol=tolerance, abs_tol=1e-9):
        raise ValueError(
            f"GGUF verifier {label} replay drifted: recorded={recorded}, replayed={replayed}, "
            f"tolerance={tolerance}"
        )


def verify_tier1_gguf(
    report_path: Path,
    *,
    config_path: Path,
    replay: bool = True,
) -> dict[str, Any]:
    report_path = report_path.resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validate_tier1_gguf_report(report)
    config = load_gguf_config(config_path)
    if report["provenance"]["config_snapshot"] != config.snapshot():
        raise ValueError("GGUF verifier config snapshot does not match the report")

    checked: list[str] = []
    for label, receipt in (
        ("FP16 source", report["reference"]["source_fp16"]),
        ("probe", report["reference"]["probe"]),
        ("base logits", report["reference"]["base_logits"]),
        (
            "historical baseline report",
            report["historical_cross_runtime_uniform_int4"]["baseline_report"],
        ),
        ("structural search report", report["search"]["structural_evidence"]),
    ):
        _verify_receipt(receipt, label)
        checked.append(label)
    for label, receipt in report["toolchain"]["receipts"].items():
        _verify_receipt(receipt, f"toolchain {label}")
        checked.append(f"toolchain {label}")
    for candidate in report["candidates"]:
        _verify_receipt(
            candidate["artifact"],
            f"candidate {candidate['schedule_fingerprint']}",
        )
        checked.append(f"candidate {candidate['schedule_fingerprint']}")
    for comparator in report["same_runtime_uniform4"]["comparators"]:
        _verify_receipt(
            comparator["artifact"],
            f"same-runtime comparator {comparator['variant_id']}",
        )
        checked.append(f"same-runtime comparator {comparator['variant_id']}")

    baseline_path = _project_path(
        report["historical_cross_runtime_uniform_int4"]["baseline_report"]["path"]
    )
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    validate_baseline_report(baseline)
    uniform4 = next(
        item for item in baseline["results"] if item["variant_id"] == "uniform-int4"
    )
    historical = report["historical_cross_runtime_uniform_int4"]
    if uniform4["artifact"]["total_bytes"] != historical["artifact_bytes"]:
        raise ValueError("GGUF verifier historical uniform INT4 bytes changed")
    if uniform4["metrics"]["kl_divergence"] != historical["kl_divergence"]:
        raise ValueError("GGUF verifier historical uniform INT4 KL changed")
    structural_path = _project_path(report["search"]["structural_evidence"]["path"])
    structural = json.loads(structural_path.read_text(encoding="utf-8"))
    validate_tier1_report(structural)

    immutable_receipt = report.get("immutable_snapshot")
    if immutable_receipt is None:
        raise ValueError("GGUF verifier requires an immutable snapshot receipt")
    immutable_path = _verify_receipt(immutable_receipt, "immutable snapshot")
    immutable_payload = json.loads(immutable_path.read_text(encoding="utf-8"))
    expected_immutable = {key: value for key, value in report.items() if key != "immutable_snapshot"}
    if canonical_json_bytes(immutable_payload) != canonical_json_bytes(expected_immutable):
        raise ValueError("GGUF verifier immutable snapshot does not match the mutable report")
    checked.append("immutable snapshot")

    replay_receipt: dict[str, Any] | None = None
    if replay and report["status"] == "accepted":
        champion_fingerprint = report["champion"]["schedule_fingerprint"]
        champion = next(
            item
            for item in report["candidates"]
            if item["schedule_fingerprint"] == champion_fingerprint
        )
        schedule = GGUFSchedule(**champion["schedule"])
        verify_root = PROJECT_ROOT / "artifacts" / "verify"
        verify_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="tier1-gguf-", dir=verify_root) as directory:
            rebuilt = Path(directory) / "model.gguf"
            quantization = _quantize(config, schedule, rebuilt)
            rebuilt_receipt = {
                "bytes": rebuilt.stat().st_size,
                "sha256": sha256_file(rebuilt),
            }
            if rebuilt_receipt["bytes"] != champion["artifact"]["bytes"]:
                raise ValueError("GGUF verifier rebuilt champion byte count changed")
            if rebuilt_receipt["sha256"] != champion["artifact"]["sha256"]:
                raise ValueError("GGUF verifier rebuilt champion hash changed")
            replayed_perplexity = _perplexity(config, rebuilt)
            replayed_bench = _bench(config, rebuilt)
            tolerance = config.replay_relative_tolerance
            for name in ("perplexity", "reference_perplexity", "kl_divergence"):
                _within(
                    float(champion["perplexity"][name]),
                    float(replayed_perplexity[name]),
                    tolerance,
                    name,
                )
            _within(
                float(champion["runtime"]["decode"]["decode_tok_per_s"]),
                float(replayed_bench["decode_tok_per_s"]),
                tolerance,
                "decode throughput",
            )
            replay_peak = max(
                int(replayed_perplexity["peak_process_tree_ram_bytes"]),
                int(replayed_bench["peak_process_tree_ram_bytes"]),
            )
            if replay_peak > report["acceptance"]["peak_ram_budget_bytes"]:
                raise ValueError("GGUF verifier replay exceeded the peak RAM budget")
            replay_receipt = {
                "artifact": rebuilt_receipt,
                "quantization": quantization,
                "perplexity": replayed_perplexity,
                "decode": replayed_bench,
                "peak_process_tree_ram_bytes": replay_peak,
                "relative_tolerance": tolerance,
            }
    elif replay:
        comparator_replays: list[dict[str, Any]] = []
        verify_root = PROJECT_ROOT / "artifacts" / "verify"
        verify_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="tier1-gguf-failed-", dir=verify_root) as directory:
            for comparator in report["same_runtime_uniform4"]["comparators"]:
                rebuilt = Path(directory) / f"{comparator['variant_id'].lower()}.gguf"
                quantization = _quantize_uniform(
                    config,
                    comparator["variant_id"],
                    rebuilt,
                )
                rebuilt_receipt = {
                    "bytes": rebuilt.stat().st_size,
                    "sha256": sha256_file(rebuilt),
                }
                if rebuilt_receipt["bytes"] != comparator["artifact"]["bytes"]:
                    raise ValueError("GGUF verifier rebuilt comparator byte count changed")
                if rebuilt_receipt["sha256"] != comparator["artifact"]["sha256"]:
                    raise ValueError("GGUF verifier rebuilt comparator hash changed")
                replayed_perplexity = _perplexity(config, rebuilt)
                replayed_bench = _bench(config, rebuilt)
                tolerance = config.replay_relative_tolerance
                for name in ("perplexity", "reference_perplexity", "kl_divergence"):
                    _within(
                        float(comparator["perplexity"][name]),
                        float(replayed_perplexity[name]),
                        tolerance,
                        f"{comparator['variant_id']} {name}",
                    )
                _within(
                    float(comparator["runtime"]["decode"]["decode_tok_per_s"]),
                    float(replayed_bench["decode_tok_per_s"]),
                    tolerance,
                    f"{comparator['variant_id']} decode throughput",
                )
                comparator_replays.append(
                    {
                        "variant_id": comparator["variant_id"],
                        "artifact": rebuilt_receipt,
                        "quantization": quantization,
                        "perplexity": replayed_perplexity,
                        "decode": replayed_bench,
                    }
                )
        replay_receipt = {"comparators": comparator_replays}

    return {
        "accepted": report["status"] == "accepted",
        "evidence_valid": True,
        "report": str(report_path),
        "checked_receipts": checked,
        "candidate_count": len(report["candidates"]),
        "champion": (
            report["champion"]["schedule_fingerprint"]
            if report["champion"] is not None
            else None
        ),
        "replay": replay_receipt,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify SQUEEZE Tier 1 GGUF evidence")
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tier1-gguf-pythia-160m.toml"),
    )
    parser.add_argument("--no-replay", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = verify_tier1_gguf(
        args.report,
        config_path=args.config,
        replay=not args.no_replay,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
