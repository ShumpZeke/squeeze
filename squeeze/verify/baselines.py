from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import onnx

from squeeze.baselines.graph import audit_quantized_graph, audit_reference_graph
from squeeze.baselines.manifest import canonical_json_bytes, validate_baseline_report
from squeeze.baselines.onnx_artifacts import (
    MODEL_ID,
    MODEL_REVISION,
    sha256_file,
    validate_cached_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _inside_project(project_root: Path, relative_path: str) -> Path:
    root = project_root.resolve()
    candidate = (root / relative_path).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Baseline path escapes the project: {relative_path}")
    return candidate


def verify_artifact_files(receipt: dict[str, Any], *, project_root: Path) -> None:
    files = receipt.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Baseline artifact receipt has no files")
    total = 0
    for entry in files:
        path = _inside_project(project_root, entry["path"])
        if not path.is_file():
            raise ValueError(f"Baseline artifact file is missing: {path}")
        actual_bytes = path.stat().st_size
        if actual_bytes != entry["bytes"]:
            raise ValueError(f"Baseline artifact bytes changed: {path}")
        actual_hash = sha256_file(path)
        if actual_hash.lower() != entry["sha256"].lower():
            raise ValueError(f"Baseline artifact fingerprint changed: {path}")
        total += actual_bytes
    if total != receipt.get("total_bytes"):
        raise ValueError("Baseline artifact total bytes changed")


def verify_snapshot_link(report: dict[str, Any], *, project_root: Path) -> dict[str, Any]:
    link = report.get("immutable_snapshot")
    if not isinstance(link, dict):
        raise ValueError("Baseline report has no immutable snapshot link")
    snapshot_path = _inside_project(project_root, link["path"])
    snapshot_bytes = snapshot_path.read_bytes()
    snapshot = json.loads(snapshot_bytes)
    if snapshot_bytes != canonical_json_bytes(snapshot):
        raise ValueError("Immutable baseline snapshot is not canonical JSON")
    if sha256_file(snapshot_path).lower() != str(link.get("sha256", "")).lower():
        raise ValueError("Immutable baseline snapshot fingerprint changed")
    canonical_payload = {key: value for key, value in report.items() if key != "immutable_snapshot"}
    if canonical_payload != snapshot:
        raise ValueError("Immutable snapshot does not match the canonical baseline report")
    return snapshot


def verify_report(report_path: Path, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validate_baseline_report(report)
    verify_snapshot_link(report, project_root=project_root)
    model_identity = report.get("model", {})
    if model_identity.get("id") != MODEL_ID or model_identity.get("revision") != MODEL_REVISION:
        raise ValueError("Baseline report model identity is not the frozen M4 model")

    receipts = []
    for result in report["results"]:
        verify_artifact_files(result["artifact"], project_root=project_root)
        manifest_link = result.get("artifact_manifest")
        if not isinstance(manifest_link, dict):
            raise ValueError("Baseline result has no artifact manifest")
        manifest_path = _inside_project(project_root, manifest_link["path"])
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest_bytes != canonical_json_bytes(manifest):
            raise ValueError("Baseline artifact manifest is not canonical JSON")
        if sha256_file(manifest_path).lower() != manifest_link["sha256"].lower():
            raise ValueError("Baseline artifact manifest fingerprint changed")
        if manifest.get("variant_id") != result["variant_id"]:
            raise ValueError("Baseline artifact manifest variant identity changed")
        if manifest.get("artifact") != result["artifact"]:
            raise ValueError("Baseline artifact manifest receipt changed")
        verify_artifact_files(manifest["artifact"], project_root=project_root)

        model_entries = [entry for entry in result["artifact"]["files"] if entry["path"].endswith(".onnx")]
        if len(model_entries) != 1:
            raise ValueError("Baseline artifact must contain exactly one ONNX model")
        model_path = _inside_project(project_root, model_entries[0]["path"])
        model = onnx.load(str(model_path), load_external_data=False)
        schedule = manifest.get("schedule")
        if not isinstance(schedule, dict) or not schedule:
            raise ValueError("Baseline artifact manifest has an empty schedule")
        if result["variant_id"] == "fp32-reference":
            if set(schedule.values()) != {"fp32"}:
                raise ValueError("Reference baseline schedule is not FP32")
            audit = audit_reference_graph(model, list(schedule))
        else:
            audit = audit_quantized_graph(model, schedule)
        if audit["scheduled_counts"] != result["capability_audit"]["scheduled_counts"]:
            raise ValueError("Baseline capability counts changed")
        runtime = validate_cached_model(model_path, threads=6)
        receipts.append(
            {
                "variant_id": result["variant_id"],
                "artifact_sha256": model_entries[0]["sha256"],
                "runtime": runtime,
                "scheduled_counts": audit["scheduled_counts"],
            }
        )
    return {
        "accepted": True,
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "results": receipts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify immutable M4 baseline evidence")
    parser.add_argument("report", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps(verify_report(args.report.resolve()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
