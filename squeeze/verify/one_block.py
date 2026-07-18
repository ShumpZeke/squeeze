from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import onnx

from squeeze.baselines.graph import audit_quantized_graph
from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.baselines.onnx_artifacts import MODEL_ID, MODEL_REVISION, sha256_file, validate_cached_model
from squeeze.genome import Schedule
from squeeze.search.report import validate_one_block_report
from squeeze.verify.baselines import verify_artifact_files, verify_snapshot_link


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _inside_project(project_root: Path, relative_path: str) -> Path:
    root = project_root.resolve()
    candidate = (root / relative_path).resolve()
    if root not in candidate.parents:
        raise ValueError(f"M5 path escapes the project: {relative_path}")
    return candidate


def verify_schedule_identity(evaluation: dict[str, Any]) -> Schedule:
    schedule = Schedule.from_dict(evaluation["schedule"])
    if schedule.canonical_dict() != evaluation["schedule"]:
        raise ValueError("M5 schedule is not in canonical block order")
    if schedule.fingerprint() != evaluation.get("schedule_fingerprint"):
        raise ValueError("M5 schedule fingerprint changed")
    protected = [
        block.path
        for block in schedule.blocks
        if block.path.startswith("gpt_neox.layers.")
        and isinstance(block.operations[0].strength, dict)
        and block.operations[0].strength.get("bits") == 8
    ]
    if protected != [evaluation.get("protected_block")]:
        raise ValueError("M5 protected block does not match its schedule")
    return schedule


def _verify_external_source(receipt: dict[str, Any]) -> None:
    path = Path(receipt["path"])
    if not path.is_file() or path.stat().st_size != receipt.get("bytes"):
        raise ValueError("M5 pinned source FP16 bytes changed")
    if sha256_file(path).lower() != str(receipt.get("sha256", "")).lower():
        raise ValueError("M5 pinned source FP16 fingerprint changed")


def verify_report(report_path: Path, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validate_one_block_report(report)
    verify_snapshot_link(report, project_root=project_root)
    model_identity = report.get("model", {})
    if model_identity.get("id") != MODEL_ID or model_identity.get("revision") != MODEL_REVISION:
        raise ValueError("M5 report model identity is not the frozen Pythia-160M model")

    source = report.get("reference", {}).get("source_fp16")
    if not isinstance(source, dict):
        raise ValueError("M5 report has no pinned source FP16 receipt")
    _verify_external_source(source)
    verify_artifact_files(report["reference"]["fp32_onnx_artifact"], project_root=project_root)

    cache = report["reference"].get("logits_cache")
    if not isinstance(cache, dict):
        raise ValueError("M5 reference logits cache receipt is missing")
    cache_path = _inside_project(project_root, cache["path"])
    if cache_path.stat().st_size != cache.get("data_bytes"):
        raise ValueError("M5 reference logits cache bytes changed")
    if sha256_file(cache_path).lower() != str(cache.get("data_sha256", "")).lower():
        raise ValueError("M5 reference logits cache fingerprint changed")

    champion_fingerprint = report["champion"]["schedule_fingerprint"]
    receipts = []
    for evaluation in report["evaluations"]:
        schedule = verify_schedule_identity(evaluation)
        verify_artifact_files(evaluation["artifact"], project_root=project_root)

        manifest_link = evaluation["artifact_manifest"]
        manifest_path = _inside_project(project_root, manifest_link["path"])
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest_bytes != canonical_json_bytes(manifest):
            raise ValueError("M5 candidate manifest is not canonical JSON")
        if sha256_file(manifest_path).lower() != manifest_link["sha256"].lower():
            raise ValueError("M5 candidate manifest fingerprint changed")
        if manifest.get("artifact") != evaluation["artifact"]:
            raise ValueError("M5 candidate manifest artifact receipt changed")
        identity = manifest.get("build_identity", {})
        if identity.get("schedule") != schedule.canonical_dict():
            raise ValueError("M5 candidate manifest schedule changed")
        if identity.get("schedule_fingerprint") != schedule.fingerprint():
            raise ValueError("M5 candidate manifest schedule fingerprint changed")

        model_entries = [
            entry for entry in evaluation["artifact"]["files"] if entry["path"].endswith(".onnx")
        ]
        if len(model_entries) != 1:
            raise ValueError("M5 candidate must contain exactly one ONNX model")
        model_path = _inside_project(project_root, model_entries[0]["path"])
        model = onnx.load(str(model_path), load_external_data=False)
        audit = audit_quantized_graph(model, evaluation["onnx_schedule"])
        if audit["scheduled_counts"] != evaluation["capability_audit"]["scheduled_counts"]:
            raise ValueError("M5 candidate operator counts changed")
        runtime = None
        if schedule.fingerprint() == champion_fingerprint:
            runtime = validate_cached_model(model_path, threads=6)
        receipts.append(
            {
                "protected_block": evaluation["protected_block"],
                "artifact_sha256": model_entries[0]["sha256"],
                "scheduled_counts": audit["scheduled_counts"],
                "runtime": runtime,
            }
        )
        del model
        gc.collect()

    return {
        "accepted": True,
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "champion": report["champion"],
        "results": receipts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify immutable SQUEEZE M5 evidence")
    parser.add_argument("report", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps(verify_report(args.report.resolve()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
