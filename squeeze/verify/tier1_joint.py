from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.search.gguf_prune import write_pruned_fp16_gguf
from squeeze.search.tier1_gguf_pipeline import (
    PROJECT_ROOT,
    _perplexity,
    _quantize,
    _quantize_uniform,
    load_gguf_config,
)
from squeeze.search.tier1_gguf import GGUFSchedule as PerLayerSchedule
from squeeze.search.tier1_joint import GGUFJointSchedule
from squeeze.search.tier1_joint_pipeline import (
    _generate_imatrix,
    _joint_bench,
    _quantize_imatrix,
    _quantize_joint,
    _select_per_layer_dynamic_baseline,
)
from squeeze.search.tier1_joint_report import validate_tier1_joint_report
from squeeze.verify.tier1_gguf import verify_tier1_gguf


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    try:
        path.relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise ValueError(f"Tier 1 joint verifier path escapes the project: {value}") from error
    return path


def _verify_receipt(receipt: dict[str, Any], label: str) -> Path:
    path = _project_path(receipt["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Tier 1 joint verifier is missing {label}: {path}")
    if path.stat().st_size != receipt["bytes"]:
        raise ValueError(f"Tier 1 joint verifier {label} byte count changed")
    if sha256_file(path) != receipt["sha256"]:
        raise ValueError(f"Tier 1 joint verifier {label} hash changed")
    return path


def _within(recorded: float, replayed: float, tolerance: float, label: str) -> None:
    if not math.isclose(recorded, replayed, rel_tol=tolerance, abs_tol=1e-9):
        raise ValueError(
            f"Tier 1 joint verifier {label} replay drifted: recorded={recorded}, "
            f"replayed={replayed}, tolerance={tolerance}"
        )


def _replay_metrics(
    *,
    recorded_perplexity: dict[str, Any],
    recorded_decode: dict[str, Any],
    replayed_perplexity: dict[str, Any],
    replayed_decode: dict[str, Any],
    tolerance: float,
    label: str,
) -> None:
    for name in ("perplexity", "reference_perplexity", "kl_divergence"):
        _within(
            float(recorded_perplexity[name]),
            float(replayed_perplexity[name]),
            tolerance,
            f"{label} {name}",
        )
    _within(
        float(recorded_decode["decode_tok_per_s"]),
        float(replayed_decode["decode_tok_per_s"]),
        tolerance,
        f"{label} decode throughput",
    )


def _replay_candidate(report: dict[str, Any]) -> dict[str, Any]:
    if report["champion"] is not None:
        fingerprint = report["champion"]["schedule_fingerprint"]
        return next(
            item
            for item in report["candidates"]
            if item["schedule_fingerprint"] == fingerprint
        )
    return min(
        report["candidates"],
        key=lambda item: (
            item["perplexity"]["perplexity_degradation_percent"],
            item["perplexity"]["kl_divergence"],
            item["artifact"]["bytes"],
            item["schedule_fingerprint"],
        ),
    )


def verify_tier1_joint(
    report_path: Path,
    *,
    config_path: Path,
    replay: bool = True,
) -> dict[str, Any]:
    report_path = _project_path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validate_tier1_joint_report(report)
    config = load_gguf_config(config_path)
    if report["provenance"]["config_snapshot"] != config.snapshot():
        raise ValueError("Tier 1 joint verifier config snapshot does not match the report")
    measurement_commit = report["provenance"]["measurement_git_commit"]
    for label, commit in (
        ("evidence", report["provenance"]["git_commit"]),
        ("measurement", measurement_commit),
    ):
        if subprocess.run(
            ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
            cwd=PROJECT_ROOT,
            check=False,
        ).returncode != 0:
            raise ValueError(f"Tier 1 joint verifier {label} commit is unavailable")
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=PROJECT_ROOT,
            check=False,
        ).returncode != 0:
            raise ValueError(f"Tier 1 joint verifier {label} commit is not an ancestor")

    checked: list[str] = []
    for label, receipt in (
        ("FP16 source", report["reference"]["source_fp16"]),
        ("probe", report["reference"]["probe"]),
        ("base logits", report["reference"]["base_logits"]),
        ("per-layer report", report["reference"]["per_layer_report"]),
        ("structural search report", report["reference"]["structural_search_report"]),
        ("calibrated imatrix", report["calibrated_baseline"]["imatrix"]),
        ("calibrated artifact", report["calibrated_baseline"]["artifact"]),
        ("dynamic artifact", report["dynamic_baseline"]["artifact"]),
    ):
        _verify_receipt(receipt, label)
        checked.append(label)
    for label, receipt in report["toolchain"]["receipts"].items():
        _verify_receipt(receipt, f"toolchain {label}")
        checked.append(f"toolchain {label}")
    for anchor in report["same_runtime_anchors"]:
        _verify_receipt(
            anchor["artifact"],
            f"same-runtime anchor {anchor['variant_id']}",
        )
        checked.append(f"same-runtime anchor {anchor['variant_id']}")
    for candidate in report["candidates"]:
        _verify_receipt(candidate["artifact"], f"candidate {candidate['schedule_fingerprint']}")
        checked.append(f"candidate {candidate['schedule_fingerprint']}")

    per_layer_result = verify_tier1_gguf(
        _project_path(report["reference"]["per_layer_report"]["path"]),
        config_path=config_path,
        replay=False,
    )
    if per_layer_result.get("evidence_valid") is not True:
        raise ValueError("Tier 1 joint verifier rejected the bound per-layer evidence")
    per_layer_report = json.loads(
        _project_path(report["reference"]["per_layer_report"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    selected_per_layer = _select_per_layer_dynamic_baseline(per_layer_report)
    dynamic_selection = report["dynamic_baseline"]["selection_protocol"]
    if (
        dynamic_selection["source_schedule_fingerprint"]
        != selected_per_layer["schedule_fingerprint"]
        or dynamic_selection["source_schedule"] != selected_per_layer["schedule"]
        or report["dynamic_baseline"]["artifact"] != selected_per_layer["artifact"]
        or report["dynamic_baseline"]["quantization"]
        != selected_per_layer["quantization"]
    ):
        raise ValueError(
            "Tier 1 joint verifier dynamic baseline is not the bound per-layer optimum"
        )

    immutable_receipt = report.get("immutable_snapshot")
    if immutable_receipt is None:
        raise ValueError("Tier 1 joint verifier requires an immutable snapshot")
    immutable_path = _verify_receipt(immutable_receipt, "immutable snapshot")
    immutable_payload = json.loads(immutable_path.read_text(encoding="utf-8"))
    expected_immutable = {
        key: value for key, value in report.items() if key != "immutable_snapshot"
    }
    if canonical_json_bytes(immutable_payload) != canonical_json_bytes(expected_immutable):
        raise ValueError("Tier 1 joint immutable snapshot does not match the mutable report")
    checked.append("immutable snapshot")

    replay_receipt: dict[str, Any] | None = None
    if replay:
        verify_root = PROJECT_ROOT / "artifacts" / "verify"
        verify_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="tier1-joint-", dir=verify_root) as directory:
            root = Path(directory)
            anchor_replays: list[dict[str, Any]] = []
            for anchor in report["same_runtime_anchors"]:
                variant = anchor["variant_id"]
                if variant == "FP16":
                    anchor_path = config.source_path
                    anchor_quant: dict[str, Any] = {
                        "quant_type": "F16",
                        "manual_override_count": 0,
                        "source_reused": True,
                    }
                else:
                    anchor_path = root / f"anchor-{variant.lower()}.gguf"
                    anchor_quant = _quantize_uniform(config, variant, anchor_path)
                if anchor_path.stat().st_size != anchor["artifact"]["bytes"]:
                    raise ValueError(f"Tier 1 joint verifier rebuilt {variant} bytes changed")
                if sha256_file(anchor_path) != anchor["artifact"]["sha256"]:
                    raise ValueError(f"Tier 1 joint verifier rebuilt {variant} hash changed")
                anchor_perplexity = _perplexity(config, anchor_path)
                anchor_decode = _joint_bench(config, anchor_path)
                _replay_metrics(
                    recorded_perplexity=anchor["perplexity"],
                    recorded_decode=anchor["runtime"]["decode"],
                    replayed_perplexity=anchor_perplexity,
                    replayed_decode=anchor_decode,
                    tolerance=config.replay_relative_tolerance,
                    label=f"{variant} anchor",
                )
                anchor_replays.append(
                    {
                        "variant_id": variant,
                        "artifact": {
                            "bytes": anchor_path.stat().st_size,
                            "sha256": sha256_file(anchor_path),
                        },
                        "quantization": anchor_quant,
                        "perplexity": anchor_perplexity,
                        "decode": anchor_decode,
                    }
                )

            rebuilt_imatrix = root / "imatrix.gguf"
            imatrix_generation = _generate_imatrix(config, rebuilt_imatrix)
            recorded_imatrix = report["calibrated_baseline"]["imatrix"]
            if rebuilt_imatrix.stat().st_size != recorded_imatrix["bytes"]:
                raise ValueError("Tier 1 joint verifier rebuilt imatrix byte count changed")
            if sha256_file(rebuilt_imatrix) != recorded_imatrix["sha256"]:
                raise ValueError("Tier 1 joint verifier rebuilt imatrix hash changed")
            canonical_imatrix = _project_path(recorded_imatrix["path"])
            if canonical_imatrix != config.imatrix_path:
                raise ValueError("Tier 1 joint verifier imatrix path drifted from config")

            calibrated_path = root / "calibrated.gguf"
            calibrated_quant = _quantize_imatrix(
                config,
                source=config.source_path,
                # llama-quantize embeds the imatrix input path in GGUF metadata.
                # The rebuilt file proved identical; use its canonical bound path
                # so byte-for-byte replay includes the same provenance metadata.
                imatrix=canonical_imatrix,
                destination=calibrated_path,
            )
            recorded_calibrated = report["calibrated_baseline"]
            if calibrated_path.stat().st_size != recorded_calibrated["artifact"]["bytes"]:
                raise ValueError("Tier 1 joint verifier rebuilt calibrated byte count changed")
            if sha256_file(calibrated_path) != recorded_calibrated["artifact"]["sha256"]:
                raise ValueError("Tier 1 joint verifier rebuilt calibrated hash changed")
            calibrated_perplexity = _perplexity(config, calibrated_path)
            calibrated_decode = _joint_bench(config, calibrated_path)
            _replay_metrics(
                recorded_perplexity=recorded_calibrated["perplexity"],
                recorded_decode=recorded_calibrated["runtime"]["decode"],
                replayed_perplexity=calibrated_perplexity,
                replayed_decode=calibrated_decode,
                tolerance=config.replay_relative_tolerance,
                label="calibrated baseline",
            )

            dynamic_schedule = PerLayerSchedule(
                **report["dynamic_baseline"]["selection_protocol"]["source_schedule"]
            )
            dynamic_path = root / "dynamic-per-layer.gguf"
            dynamic_quant = _quantize(config, dynamic_schedule, dynamic_path)
            recorded_dynamic = report["dynamic_baseline"]
            if dynamic_path.stat().st_size != recorded_dynamic["artifact"]["bytes"]:
                raise ValueError("Tier 1 joint verifier rebuilt dynamic byte count changed")
            if sha256_file(dynamic_path) != recorded_dynamic["artifact"]["sha256"]:
                raise ValueError("Tier 1 joint verifier rebuilt dynamic hash changed")
            dynamic_perplexity = _perplexity(config, dynamic_path)
            dynamic_decode = _joint_bench(config, dynamic_path)
            _replay_metrics(
                recorded_perplexity=recorded_dynamic["perplexity"],
                recorded_decode=recorded_dynamic["runtime"]["decode"],
                replayed_perplexity=dynamic_perplexity,
                replayed_decode=dynamic_decode,
                tolerance=config.replay_relative_tolerance,
                label="dynamic baseline",
            )

            selected = _replay_candidate(report)
            payload = dict(selected["schedule"])
            payload.pop("remapped_protected_block")
            schedule = GGUFJointSchedule(**payload)
            pruned_path = root / "pruned-f16.gguf"
            prune = write_pruned_fp16_gguf(
                config.source_path,
                pruned_path,
                dropped_block=schedule.dropped_block,
            )
            recorded_prune = selected["prune_transform"]
            for key in (
                "bytes",
                "sha256",
                "source_block_count",
                "output_block_count",
                "dropped_block",
                "dropped_tensor_count",
                "retained_tensor_count",
            ):
                if prune[key] != recorded_prune[key]:
                    raise ValueError(f"Tier 1 joint verifier rebuilt prune {key} changed")

            candidate_path = root / "candidate.gguf"
            candidate_quant = _quantize_joint(
                config,
                schedule=schedule,
                source=pruned_path,
                destination=candidate_path,
            )
            if candidate_path.stat().st_size != selected["artifact"]["bytes"]:
                raise ValueError("Tier 1 joint verifier rebuilt candidate byte count changed")
            if sha256_file(candidate_path) != selected["artifact"]["sha256"]:
                raise ValueError("Tier 1 joint verifier rebuilt candidate hash changed")
            candidate_perplexity = _perplexity(config, candidate_path)
            candidate_decode = _joint_bench(config, candidate_path)
            _replay_metrics(
                recorded_perplexity=selected["perplexity"],
                recorded_decode=selected["runtime"]["decode"],
                replayed_perplexity=candidate_perplexity,
                replayed_decode=candidate_decode,
                tolerance=config.replay_relative_tolerance,
                label="selected joint candidate",
            )
            replay_peak = max(
                int(candidate_perplexity["peak_process_tree_ram_bytes"]),
                int(candidate_decode["peak_process_tree_ram_bytes"]),
            )
            if replay_peak > report["acceptance"]["peak_ram_budget_bytes"]:
                raise ValueError("Tier 1 joint verifier replay exceeded the RAM budget")
            replay_receipt = {
                "same_runtime_anchors": anchor_replays,
                "imatrix": {
                    "bytes": rebuilt_imatrix.stat().st_size,
                    "sha256": sha256_file(rebuilt_imatrix),
                    "generation": imatrix_generation,
                },
                "calibrated": {
                    "artifact": {
                        "bytes": calibrated_path.stat().st_size,
                        "sha256": sha256_file(calibrated_path),
                    },
                    "quantization": calibrated_quant,
                    "perplexity": calibrated_perplexity,
                    "decode": calibrated_decode,
                },
                "dynamic": {
                    "artifact": {
                        "bytes": dynamic_path.stat().st_size,
                        "sha256": sha256_file(dynamic_path),
                    },
                    "quantization": dynamic_quant,
                    "perplexity": dynamic_perplexity,
                    "decode": dynamic_decode,
                },
                "candidate": {
                    "schedule_fingerprint": selected["schedule_fingerprint"],
                    "prune_transform": {key: value for key, value in prune.items() if key != "path"},
                    "artifact": {
                        "bytes": candidate_path.stat().st_size,
                        "sha256": sha256_file(candidate_path),
                    },
                    "quantization": candidate_quant,
                    "perplexity": candidate_perplexity,
                    "decode": candidate_decode,
                    "peak_process_tree_ram_bytes": replay_peak,
                },
                "relative_tolerance": config.replay_relative_tolerance,
            }

    return {
        "accepted": report["status"] == "accepted",
        "evidence_valid": True,
        "highest_risk_assumption_supported": (
            report["acceptance"]["highest_risk_assumption_status"] == "supported"
        ),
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
    parser = argparse.ArgumentParser(description="Verify SQUEEZE Tier 1 joint evidence")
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
    result = verify_tier1_joint(
        args.report,
        config_path=args.config,
        replay=not args.no_replay,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
