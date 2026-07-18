from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
from typing import Mapping, Sequence

import onnx

from squeeze.baselines.graph import audit_reference_graph, discover_weight_matmuls
from squeeze.baselines.onnx_artifacts import sha256_file, validate_cached_model
from squeeze.genome import Schedule
from squeeze.meta_optimizer.outer import (
    OUTER_ROLES,
    compare_outer_results,
    load_outer_config,
    select_collection_schedules,
    select_frozen_schedules,
    summarize_outer_collection,
)
from squeeze.baselines.manifest import content_sha256
from squeeze.search.pipeline import PROJECT_ROOT
from squeeze.search.tier1 import node_target_path, schedule_assignments
from squeeze.search.tier1_artifacts import audit_tier1_graph
from squeeze.search.tier1_pipeline import load_tier1_config
from squeeze.verify.meta_optimizer import _close, _verify_receipt, verify_report


def _finite(value: object, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"outer {name} must be finite")
    return result


def _verify_fp16_equivalent_source(
    receipt: object,
    *,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Independently recompute the outer checkpoint's normalized size receipt."""
    from safetensors import safe_open

    if not isinstance(receipt, Mapping):
        raise ValueError("outer FP16-equivalent source receipt is missing")
    actual = receipt.get("actual_file")
    if not isinstance(actual, Mapping):
        raise ValueError("outer FP16-equivalent source file receipt is missing")
    root = Path(project_root).resolve()
    path = (root / str(actual.get("path") or "")).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("outer FP16-equivalent source path escapes project root") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(actual.get("bytes", -1)):
        raise ValueError("outer FP16-equivalent source file byte count changed")
    if sha256_file(path) != actual.get("sha256"):
        raise ValueError("outer FP16-equivalent source file hash changed")

    normalized_width = {
        "BOOL": 1,
        "I8": 1,
        "U8": 1,
        "I16": 2,
        "U16": 2,
        "I32": 4,
        "U32": 4,
        "I64": 8,
        "U64": 8,
        "F16": 2,
        "BF16": 2,
        "F32": 2,
        "F64": 2,
    }
    elements_by_dtype: dict[str, int] = {}
    tensor_count = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name in handle.keys():
            tensor = handle.get_slice(name)
            dtype = str(tensor.get_dtype())
            if dtype not in normalized_width:
                raise ValueError(f"Unsupported outer checkpoint dtype: {dtype}")
            elements = math.prod(int(dimension) for dimension in tensor.get_shape())
            elements_by_dtype[dtype] = elements_by_dtype.get(dtype, 0) + elements
            tensor_count += 1
    normalized_bytes_by_dtype = {
        dtype: elements * normalized_width[dtype]
        for dtype, elements in sorted(elements_by_dtype.items())
    }
    expected = {
        "size_reference": "fp16-equivalent-tensor-bytes",
        "bytes": sum(normalized_bytes_by_dtype.values()),
        "tensor_count": tensor_count,
        "elements_by_dtype": dict(sorted(elements_by_dtype.items())),
        "normalized_bytes_by_dtype": normalized_bytes_by_dtype,
        "actual_file": dict(actual),
    }
    if dict(receipt) != expected:
        raise ValueError("outer FP16-equivalent source receipt does not recompute")
    return path


def _validate_repeat_samples(
    samples: object,
    *,
    repeats: int,
    require_fitness: bool,
) -> tuple[list[float], list[float], list[float]]:
    if not isinstance(samples, list) or len(samples) != repeats:
        raise ValueError("outer sample count does not match protocol")
    seen: set[int] = set()
    fitness: list[float] = []
    speed: list[float] = []
    kl: list[float] = []
    for sample in samples:
        if not isinstance(sample, Mapping):
            raise ValueError("outer sample is not an object")
        repeat = int(sample.get("repeat", 0))
        order_index = int(sample.get("order_index", -1))
        if repeat < 1 or repeat > repeats or repeat in seen or order_index < 0:
            raise ValueError("outer sample repeat or order index is invalid")
        seen.add(repeat)
        sample_kl = _finite(sample.get("kl_divergence"), name="KL")
        sample_speed = _finite(sample.get("tok_per_s"), name="speed")
        if sample_kl < 0 or sample_speed <= 0:
            raise ValueError("outer sample is outside its metric domain")
        kl.append(sample_kl)
        speed.append(sample_speed)
        if require_fitness:
            fitness.append(_finite(sample.get("fitness"), name="fitness"))
    return fitness, speed, kl


def validate_outer_metrics(report: Mapping[str, object]) -> dict[str, object]:
    protocol = report.get("protocol")
    revisions = report.get("revisions")
    if not isinstance(protocol, Mapping) or not isinstance(revisions, list):
        raise ValueError("outer report is missing protocol or revisions")
    mode = str(protocol.get("mode") or "promotion")
    if mode not in {"promotion", "collection"}:
        raise ValueError("outer protocol mode is invalid")
    repeats = int(protocol.get("repeats_per_role", 0))
    if repeats < 3 or repeats % 2 == 0:
        raise ValueError("outer repeats must be an odd integer of at least 3")
    weights = {
        "size": _finite(protocol.get("size_weight"), name="size weight"),
        "speed": _finite(protocol.get("speed_weight"), name="speed weight"),
        "kl": _finite(protocol.get("kl_weight"), name="KL weight"),
    }
    if len(revisions) < 2:
        raise ValueError("outer report requires at least two revisions")

    for revision in revisions:
        if not isinstance(revision, Mapping):
            raise ValueError("outer revision is not an object")
        source_fp16 = revision.get("source_fp16")
        reference = revision.get("reference")
        candidates = revision.get("candidates")
        if (
            not isinstance(source_fp16, Mapping)
            or not isinstance(reference, Mapping)
            or not isinstance(candidates, list)
        ):
            raise ValueError("outer revision is missing source, reference, or candidates")
        source_bytes = int(source_fp16.get("bytes", 0))
        if source_bytes <= 0:
            raise ValueError("outer source byte count is invalid")
        _, reference_speeds, reference_kl = _validate_repeat_samples(
            reference.get("samples"),
            repeats=repeats,
            require_fitness=False,
        )
        reference_speed = float(statistics.median(reference_speeds))
        if not _close(reference.get("median_tok_per_s"), reference_speed):
            raise ValueError("outer reference median speed does not recompute")
        if not _close(reference.get("median_kl_divergence"), statistics.median(reference_kl)):
            raise ValueError("outer reference median KL does not recompute")

        roles: set[str] = set()
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError("outer candidate is not an object")
            role = str(candidate.get("role") or "")
            artifact = candidate.get("artifact")
            summary = candidate.get("summary")
            if (
                (mode == "promotion" and role not in OUTER_ROLES)
                or not role
                or role in roles
                or not isinstance(artifact, Mapping)
                or not isinstance(summary, Mapping)
            ):
                raise ValueError("outer candidate role, artifact, or summary is invalid")
            roles.add(role)
            artifact_bytes = int(artifact.get("total_bytes", 0))
            if artifact_bytes <= 0:
                raise ValueError("outer candidate artifact byte count is invalid")
            fitness, speeds, kl_values = _validate_repeat_samples(
                candidate.get("samples"),
                repeats=repeats,
                require_fitness=True,
            )
            for sample, sample_fitness in zip(candidate["samples"], fitness, strict=True):
                if int(sample.get("artifact_bytes", 0)) != artifact_bytes:
                    raise ValueError("outer sample artifact bytes differ from receipt")
                expected = (
                    weights["size"] * math.log2(source_bytes / artifact_bytes)
                    + weights["speed"] * math.log2(float(sample["tok_per_s"]) / reference_speed)
                    - weights["kl"] * float(sample["kl_divergence"])
                )
                if not _close(sample_fitness, expected):
                    raise ValueError("outer sample fitness does not recompute")
            expected_summary = {
                "median_fitness": float(statistics.median(fitness)),
                "min_fitness": min(fitness),
                "max_fitness": max(fitness),
                "median_tok_per_s": float(statistics.median(speeds)),
                "min_tok_per_s": min(speeds),
                "max_tok_per_s": max(speeds),
                "median_kl_divergence": float(statistics.median(kl_values)),
            }
            if set(summary) != set(expected_summary):
                raise ValueError("outer candidate summary fields differ from verifier contract")
            for name, expected in expected_summary.items():
                if not _close(summary[name], expected):
                    raise ValueError(f"outer candidate summary does not recompute: {name}")
        if mode == "promotion" and roles != set(OUTER_ROLES):
            raise ValueError("outer revision does not contain all frozen roles")

    computed = (
        compare_outer_results(revisions)
        if mode == "promotion"
        else summarize_outer_collection(revisions)
    )
    recorded = report.get("comparison")
    if not isinstance(recorded, Mapping) or set(recorded) != set(computed):
        raise ValueError("outer comparison fields differ from verifier contract")
    if json.dumps(recorded, sort_keys=True) != json.dumps(computed, sort_keys=True):
        raise ValueError("outer comparison does not recompute")
    if report.get("status") != computed["status"]:
        raise ValueError("outer report status does not match comparison")
    return computed


def _artifact_model_path(artifact: Mapping[str, object]) -> Path:
    files = artifact.get("files")
    if not isinstance(files, list):
        raise ValueError("outer artifact has no file receipts")
    total = 0
    model_paths = []
    for receipt in files:
        path = _verify_receipt(receipt)
        total += path.stat().st_size
        if str(receipt.get("path") or "").endswith("/model.onnx"):
            model_paths.append(path)
    if total != int(artifact.get("total_bytes", -1)) or len(model_paths) != 1:
        raise ValueError("outer artifact total or model receipt is invalid")
    return model_paths[0]


def verify_outer_report(report_path: Path) -> dict[str, object]:
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise ValueError("outer report schema_version must be 1")
    report_protocol = report.get("protocol")
    if not isinstance(report_protocol, Mapping):
        raise ValueError("outer report protocol is missing")
    mode = str(report_protocol.get("mode") or "promotion")
    expected_milestone = (
        "M6L-cross-revision-outer-test"
        if mode == "promotion"
        else "M6L-cross-revision-outer-collection"
    )
    if mode not in {"promotion", "collection"} or report.get("milestone") != expected_milestone:
        raise ValueError("outer report milestone is invalid")
    provenance = report.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("outer report provenance is missing")
    config_path = _verify_receipt(provenance["config"])
    tier1_config_path = _verify_receipt(provenance["tier1_config"])
    active_path = _verify_receipt(provenance["active_report"])
    source_path = _verify_receipt(provenance["source_report"])
    commit = str(provenance.get("git_commit") or "")
    commit_check = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
    )
    if commit_check.returncode:
        raise ValueError("outer provenance commit does not exist")

    immutable_path = _verify_receipt(report["immutable_snapshot"])
    immutable = json.loads(immutable_path.read_text(encoding="utf-8"))
    mutable_payload = {key: value for key, value in report.items() if key != "immutable_snapshot"}
    if immutable != mutable_payload:
        raise ValueError("outer immutable snapshot differs from report payload")

    inner_verification = verify_report(active_path)
    if report.get("inner_verification") != inner_verification:
        raise ValueError("outer inner verification does not recompute")
    active_report = json.loads(active_path.read_text(encoding="utf-8"))
    source_report = json.loads(source_path.read_text(encoding="utf-8"))
    frozen = (
        select_frozen_schedules(active_report, source_report)
        if mode == "promotion"
        else select_collection_schedules(active_report)
    )
    selection_field = "frozen_schedules" if mode == "promotion" else "collection_schedules"
    selection_hash_field = (
        "frozen_selection_sha256"
        if mode == "promotion"
        else "collection_selection_sha256"
    )
    if report.get(selection_field) != list(frozen) and report.get(selection_field) != frozen:
        raise ValueError("outer schedule selection does not recompute")
    if report.get(selection_hash_field) != content_sha256(frozen):
        raise ValueError("outer schedule selection hash does not recompute")

    outer_config = load_outer_config(config_path)
    tier1_config = load_tier1_config(tier1_config_path)
    if (
        outer_config.active_report_path.resolve() != active_path
        or outer_config.tier1_config_path.resolve() != tier1_config_path
        or outer_config.output_path.resolve() != report_path
        or outer_config.mode != mode
    ):
        raise ValueError("outer config paths differ from report provenance")
    protocol = report.get("protocol")
    if (
        not isinstance(protocol, Mapping)
        or str(protocol.get("mode") or "promotion") != outer_config.mode
        or int(protocol.get("repeats_per_role", 0)) != outer_config.repeats
        or not _close(protocol.get("size_weight"), tier1_config.size_weight)
        or not _close(protocol.get("speed_weight"), tier1_config.speed_weight)
        or not _close(protocol.get("kl_weight"), tier1_config.kl_weight)
    ):
        raise ValueError("outer protocol differs from config")
    if report.get("probe_sha256") != active_report.get("reference", {}).get("probe_sha256"):
        raise ValueError("outer probe differs from accepted inner evaluator")
    expected_models = [(model.label, model.branch, model.revision) for model in outer_config.outer_models]
    revisions = report.get("revisions")
    if not isinstance(revisions, list):
        raise ValueError("outer revisions are missing")
    actual_models = [
        (str(item.get("label")), str(item.get("branch")), str(item.get("revision")))
        for item in revisions
    ]
    if actual_models != expected_models or report.get("model_id") != tier1_config.model_id:
        raise ValueError("outer model identity differs from config")

    candidates_verified = 0
    samples_verified = 0
    for revision in revisions:
        snapshot_paths = {
            Path(str(receipt.get("path") or "")).name: _verify_receipt(receipt)
            for receipt in revision.get("snapshot", [])
        }
        tokenizer_contract = revision.get("tokenizer_contract")
        if not isinstance(tokenizer_contract, Mapping):
            raise ValueError("outer tokenizer receipts are missing")
        if (
            tokenizer_contract.get("semantic_match") is not True
            or tokenizer_contract.get("ignored_config_fields")
            != list(outer_config.tokenizer.ignored_config_fields)
            or tokenizer_contract.get("tokenizer_json_sha256")
            != outer_config.tokenizer.tokenizer_json_sha256
            or tokenizer_contract.get("special_tokens_map_sha256")
            != outer_config.tokenizer.special_tokens_map_sha256
            or tokenizer_contract.get("tokenizer_config_semantic_sha256")
            != outer_config.tokenizer.tokenizer_config_semantic_sha256
        ):
            raise ValueError("outer tokenizer contract differs from config")
        tokenizer_path = snapshot_paths.get("tokenizer.json")
        special_path = snapshot_paths.get("special_tokens_map.json")
        config_path = snapshot_paths.get("tokenizer_config.json")
        if (
            tokenizer_path is None
            or special_path is None
            or config_path is None
            or sha256_file(tokenizer_path) != outer_config.tokenizer.tokenizer_json_sha256
            or sha256_file(special_path) != outer_config.tokenizer.special_tokens_map_sha256
            or sha256_file(config_path)
            != tokenizer_contract.get("tokenizer_config_outer_sha256")
        ):
            raise ValueError("outer tokenizer file hashes do not recompute")
        semantic_payload = json.loads(config_path.read_text(encoding="utf-8"))
        for field in outer_config.tokenizer.ignored_config_fields:
            semantic_payload.pop(field, None)
        if content_sha256(semantic_payload) != outer_config.tokenizer.tokenizer_config_semantic_sha256:
            raise ValueError("outer tokenizer semantic config hash does not recompute")
        branch_receipt = revision.get("branch_receipt")
        if (
            not isinstance(branch_receipt, Mapping)
            or branch_receipt.get("branch") != revision.get("branch")
            or branch_receipt.get("resolved_commit") != revision.get("revision")
        ):
            raise ValueError("outer official branch receipt is invalid")
        source_path = _verify_fp16_equivalent_source(revision["source_fp16"])
        if snapshot_paths.get("model.safetensors") != source_path:
            raise ValueError("outer size reference differs from the pinned snapshot")
        reference = revision.get("reference")
        if not isinstance(reference, Mapping):
            raise ValueError("outer reference is missing")
        reference_model_path = _artifact_model_path(reference["artifact"])
        runtime = validate_cached_model(reference_model_path, threads=tier1_config.threads)
        reference_graph = onnx.load(str(reference_model_path), load_external_data=False)
        weight_nodes = discover_weight_matmuls(reference_graph)
        reference_audit = audit_reference_graph(reference_graph, weight_nodes)
        reference_audit["runtime_validation"] = runtime
        if reference.get("capability_audit") != reference_audit:
            raise ValueError("outer reference capability audit does not recompute")
        logits_path = _verify_receipt(reference["logits_cache"])
        logits_manifest = reference.get("logits_manifest")
        if (
            not isinstance(logits_manifest, Mapping)
            or logits_manifest.get("data_sha256") != sha256_file(logits_path)
            or int(logits_manifest.get("data_bytes", -1)) != logits_path.stat().st_size
        ):
            raise ValueError("outer reference logits cache receipt is invalid")

        frozen_by_role = {str(item["role"]): item for item in frozen}
        for candidate in revision.get("candidates", []):
            role = str(candidate.get("role") or "")
            frozen_item = frozen_by_role.get(role)
            if frozen_item is None:
                raise ValueError("outer candidate role is not frozen")
            if candidate.get("source_schedule_fingerprint") != frozen_item["source_schedule_fingerprint"]:
                raise ValueError("outer candidate source schedule changed")
            outer_schedule = Schedule.from_dict(candidate["outer_schedule"])
            if outer_schedule.fingerprint() != candidate.get("outer_schedule_fingerprint"):
                raise ValueError("outer candidate schedule fingerprint changed")
            if (
                outer_schedule.model_id != tier1_config.model_id
                or outer_schedule.model_revision != revision.get("revision")
                or outer_schedule.tokenizer_revision != revision.get("revision")
                or outer_schedule.target_runtime != tier1_config.target_runtime
            ):
                raise ValueError("outer candidate schedule identity differs from revision")
            candidate_model_path = _artifact_model_path(candidate["artifact"])
            _verify_receipt(candidate["artifact_manifest"])
            assignments = schedule_assignments(Schedule.from_dict(frozen_item["source_schedule"]))
            node_specs = {name: assignments[node_target_path(name)] for name in weight_nodes}
            audit = audit_tier1_graph(
                onnx.load(str(candidate_model_path), load_external_data=False),
                node_specs,
            )
            if candidate.get("capability_audit") != audit:
                raise ValueError("outer candidate capability audit does not recompute")
            candidates_verified += 1
            samples_verified += len(candidate.get("samples", []))

    comparison = validate_outer_metrics(report)
    return {
        "evidence_valid": True,
        "accepted": comparison["accepted"],
        "status": comparison["status"],
        "report_sha256": sha256_file(report_path),
        "immutable_sha256": sha256_file(immutable_path),
        "revisions_verified": len(revisions),
        "candidates_verified": candidates_verified,
        "samples_verified": samples_verified,
        "comparison": comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SQUEEZE cross-revision outer evidence")
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = verify_outer_report(args.report)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] == "outer-collection-complete":
        return 0
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
