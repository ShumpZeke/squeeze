from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import onnx

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.baselines.onnx_artifacts import MODEL_ID, MODEL_REVISION, sha256_file, validate_cached_model
from squeeze.genome import Schedule
from squeeze.search.tier1 import schedule_to_node_specs
from squeeze.search.tier1_artifacts import audit_tier1_graph
from squeeze.search.tier1_pipeline import _profile_stage1_provider_placement
from squeeze.search.tier1_report import validate_tier1_report
from squeeze.verify.baselines import verify_artifact_files, verify_snapshot_link


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _inside_project(project_root: Path, relative_path: str) -> Path:
    root = project_root.resolve()
    candidate = (root / relative_path).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Tier 1 path escapes the project: {relative_path}")
    return candidate


def verify_schedule_identity(evaluation: dict[str, Any]) -> Schedule:
    schedule = Schedule.from_dict(evaluation["schedule"])
    if schedule.canonical_dict() != evaluation["schedule"]:
        raise ValueError("Tier 1 schedule is not canonical")
    if schedule.fingerprint() != evaluation.get("schedule_fingerprint"):
        raise ValueError("Tier 1 schedule fingerprint changed")
    return schedule


def _verify_file(path: Path, *, byte_count: int, sha256: str, label: str) -> None:
    if not path.is_file() or path.stat().st_size != byte_count:
        raise ValueError(f"{label} bytes changed")
    if sha256_file(path).lower() != sha256.lower():
        raise ValueError(f"{label} fingerprint changed")


def verify_report(report_path: Path, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    validate_tier1_report(report)
    verify_snapshot_link(report, project_root=project_root)
    model = report.get("model", {})
    if model.get("id") != MODEL_ID or model.get("revision") != MODEL_REVISION:
        raise ValueError("Tier 1 report model identity changed")

    source = report["reference"]["source_fp16"]
    _verify_file(
        Path(source["path"]),
        byte_count=source["bytes"],
        sha256=source["sha256"],
        label="Tier 1 FP16 source",
    )
    verify_artifact_files(report["reference"]["fp32_onnx_artifact"], project_root=project_root)
    for cache_name in ("fitness_logits_cache", "heldout_logits_cache"):
        cache = report["reference"][cache_name]
        _verify_file(
            _inside_project(project_root, cache["path"]),
            byte_count=cache["data_bytes"],
            sha256=cache["data_sha256"],
            label=f"Tier 1 {cache_name}",
        )
    speed_reference = report["reference"]["stage1_fp32_target_cpu"]
    speed_cache = speed_reference["cache"]
    speed_cache_path = _inside_project(project_root, speed_cache["path"])
    _verify_file(
        speed_cache_path,
        byte_count=speed_cache["bytes"],
        sha256=speed_cache["sha256"],
        label="Tier 1 Stage 1 reference-speed cache",
    )
    speed_payload = json.loads(speed_cache_path.read_text(encoding="utf-8"))
    if (
        speed_payload.get("identity") != speed_cache.get("identity")
        or speed_payload.get("metrics")
        != {
            "kl_divergence": speed_reference["kl_divergence"],
            "tok_per_s": speed_reference["tok_per_s"],
        }
    ):
        raise ValueError("Tier 1 Stage 1 reference-speed cache payload changed")

    stage2_reference = report["reference"]["stage2_fp32"]
    baseline_receipt = stage2_reference["baseline_report"]
    baseline_path = _inside_project(project_root, baseline_receipt["path"])
    _verify_file(
        baseline_path,
        byte_count=baseline_receipt["bytes"],
        sha256=baseline_receipt["sha256"],
        label="Tier 1 committed baseline report",
    )
    baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    fp32 = next(
        item for item in baseline_payload.get("results", [])
        if item.get("variant_id") == "fp32-reference"
    )
    uniform4 = next(
        item for item in baseline_payload.get("results", [])
        if item.get("variant_id") == "uniform-int4"
    )
    if fp32.get("metrics") != stage2_reference["metrics"]:
        raise ValueError("Tier 1 Stage 2 FP32 metrics differ from the committed baseline")
    if report["reference"]["committed_uniform_int4"] != {
        "artifact_bytes": uniform4["artifact"]["total_bytes"],
        "kl_divergence": uniform4["metrics"]["kl_divergence"],
    }:
        raise ValueError("Tier 1 uniform INT4 comparison differs from the committed baseline")

    checkpoint = report["search"]["checkpoint"]
    checkpoint_path = _inside_project(project_root, checkpoint["path"])
    _verify_file(
        checkpoint_path,
        byte_count=checkpoint["bytes"],
        sha256=checkpoint["sha256"],
        label="Tier 1 checkpoint",
    )
    checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint_payload.get("generation") != report["search"]["generation"]:
        raise ValueError("Tier 1 checkpoint generation differs from the report")
    if (
        checkpoint_payload.get("resume_count") != report["search"].get("resume_count")
        or checkpoint_payload.get("resume_count", 0) < 1
    ):
        raise ValueError("Tier 1 checkpoint does not prove a completed resume")
    if checkpoint_payload.get("proposer_model_id") != "lm-studio:" + report["local_llm"]["model"]:
        raise ValueError("Tier 1 checkpoint proposer identity changed")
    if checkpoint_payload.get("proposer_state") != report["local_llm"].get("proposal_stats"):
        raise ValueError("Tier 1 checkpoint proposer accounting changed")
    if checkpoint_payload.get("protocol_identity", {}).get("evaluation_identity") != report.get(
        "evaluation_identity"
    ):
        raise ValueError("Tier 1 checkpoint evaluator identity changed")

    champion = report["champion"]["schedule_fingerprint"]
    champion_stage2 = next(
        item for item in report["stage2_frontier"]
        if item["schedule_fingerprint"] == champion
    )
    receipts = []
    champion_model_path: Path | None = None
    for evaluation in report["evaluations"]:
        schedule = verify_schedule_identity(evaluation)
        node_names = list(evaluation["node_specs"])
        expected = schedule_to_node_specs(schedule, node_names)
        if {name: spec.label for name, spec in expected.items()} != evaluation["node_specs"]:
            raise ValueError("Tier 1 schedule-to-node mapping changed")
        verify_artifact_files(evaluation["artifact"], project_root=project_root)

        manifest_link = evaluation["artifact_manifest"]
        manifest_path = _inside_project(project_root, manifest_link["path"])
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest_bytes != canonical_json_bytes(manifest):
            raise ValueError("Tier 1 candidate manifest is not canonical JSON")
        if sha256_file(manifest_path).lower() != manifest_link["sha256"].lower():
            raise ValueError("Tier 1 candidate manifest fingerprint changed")
        if manifest.get("artifact") != evaluation["artifact"]:
            raise ValueError("Tier 1 candidate manifest artifact changed")
        identity = manifest.get("build_identity", {})
        if identity.get("schedule") != schedule.canonical_dict():
            raise ValueError("Tier 1 candidate manifest schedule changed")
        if identity.get("node_specs") != evaluation["node_specs"]:
            raise ValueError("Tier 1 candidate manifest node specs changed")

        model_entries = [
            entry for entry in evaluation["artifact"]["files"] if entry["path"].endswith(".onnx")
        ]
        if len(model_entries) != 1:
            raise ValueError("Tier 1 candidate must contain exactly one ONNX model")
        model_path = _inside_project(project_root, model_entries[0]["path"])
        graph = onnx.load(str(model_path), load_external_data=False)
        audit = audit_tier1_graph(graph, expected)
        if audit["scheduled_counts"] != evaluation["capability_audit"]["scheduled_counts"]:
            raise ValueError("Tier 1 candidate capability counts changed")
        runtime = None
        if schedule.fingerprint() == champion:
            champion_model_path = model_path
            runtime = validate_cached_model(model_path, threads=6)
            if {"accepted": True, **runtime} != champion_stage2["runtime"]:
                raise ValueError("Tier 1 champion Stage 2 runtime receipt changed")
        receipts.append(
            {
                "schedule_fingerprint": schedule.fingerprint(),
                "artifact_sha256": model_entries[0]["sha256"],
                "scheduled_counts": audit["scheduled_counts"],
                "runtime": runtime,
            }
        )
        del graph
        gc.collect()

    if champion_model_path is None:
        raise ValueError("Tier 1 champion artifact is absent from evaluations")
    provider_audit = _profile_stage1_provider_placement(
        champion_model_path,
        threads=int(report["provenance"]["config_snapshot"]["threads"]),
    )
    recorded_provider_audit = report["stage1_provider_audit"]
    if (
        provider_audit["scheduled_operator_counts"]
        != recorded_provider_audit["scheduled_operator_counts"]
        or provider_audit["scheduled_operator_total"]
        != recorded_provider_audit["scheduled_operator_total"]
    ):
        raise ValueError("Tier 1 Stage 1 CUDA provider placement changed")

    return {
        "accepted": True,
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "champion": report["champion"],
        "dominating_schedules": report["uniform_int4_comparison"]["dominating_schedule_fingerprints"],
        "stage1_provider_audit": provider_audit,
        "results": receipts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify immutable SQUEEZE Tier 1 evidence")
    parser.add_argument("report", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(json.dumps(verify_report(args.report.resolve()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
