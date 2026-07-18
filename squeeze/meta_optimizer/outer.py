from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import tomllib
from typing import Any, Mapping, Sequence

import onnx

from squeeze.baselines.graph import discover_weight_matmuls
from squeeze.baselines.manifest import content_sha256, write_content_addressed_json
from squeeze.baselines.onnx_artifacts import (
    artifact_receipt,
    ensure_reference_model,
    sha256_file,
)
from squeeze.eval.tier0 import (
    _prepare_tier0_assets,
    _prepare_tier0_data_cache,
    write_json_atomic,
)
from squeeze.genome import Schedule
from squeeze.search.pipeline import (
    PROJECT_ROOT,
    _disk_guardrail,
    _reference_cache,
)
from squeeze.search.tier1 import (
    PrecisionSpec,
    node_target_path,
    pythia_weight_layout,
    schedule_assignments,
)
from squeeze.search.tier1_artifacts import ensure_tier1_candidate
from squeeze.search.tier1_pipeline import (
    _git_commit,
    _inside_project,
    _measure_stage1,
    _reference_cache_config,
    _require_reproducible_git_state,
    _tier0_protocol,
    load_tier1_config,
)
from squeeze.verify.meta_optimizer import verify_report


COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
OUTER_ROLES = ("learned", "matched-random", "local-llm")


@dataclass(frozen=True)
class OuterModel:
    label: str
    branch: str
    revision: str


@dataclass(frozen=True)
class TokenizerContract:
    tokenizer_json_sha256: str
    special_tokens_map_sha256: str
    tokenizer_config_semantic_sha256: str
    ignored_config_fields: tuple[str, ...]


@dataclass(frozen=True)
class OuterConfig:
    schema_version: int
    mode: str
    tier1_config_path: Path
    active_report_path: Path
    output_path: Path
    repeats: int
    tokenizer: TokenizerContract
    outer_models: tuple[OuterModel, ...]


def load_outer_config(path: Path) -> OuterConfig:
    path = Path(path).resolve()
    payload = tomllib.loads(path.read_text(encoding="utf-8"))

    def resolve(value: object) -> Path:
        candidate = Path(str(value))
        return candidate.resolve() if candidate.is_absolute() else (path.parent / candidate).resolve()

    models = tuple(
        OuterModel(
            label=str(item["label"]),
            branch=str(item["branch"]),
            revision=str(item["revision"]),
        )
        for item in payload.get("outer_models", ())
    )
    tokenizer = payload.get("tokenizer")
    if not isinstance(tokenizer, dict):
        raise ValueError("outer config is missing the tokenizer contract")
    config = OuterConfig(
        schema_version=int(payload["schema_version"]),
        mode=str(payload.get("mode", "promotion")),
        tier1_config_path=resolve(payload["tier1_config_path"]),
        active_report_path=resolve(payload["active_report_path"]),
        output_path=resolve(payload["output_path"]),
        repeats=int(payload["repeats"]),
        tokenizer=TokenizerContract(
            tokenizer_json_sha256=str(tokenizer["tokenizer_json_sha256"]),
            special_tokens_map_sha256=str(tokenizer["special_tokens_map_sha256"]),
            tokenizer_config_semantic_sha256=str(
                tokenizer["tokenizer_config_semantic_sha256"]
            ),
            ignored_config_fields=tuple(str(value) for value in tokenizer["ignored_config_fields"]),
        ),
        outer_models=models,
    )
    if config.schema_version != 1:
        raise ValueError("outer config schema_version must be 1")
    if config.mode not in {"promotion", "collection"}:
        raise ValueError("outer config mode must be promotion or collection")
    if config.repeats < 3 or config.repeats % 2 == 0:
        raise ValueError("outer repeats must be an odd integer of at least 3")
    if len(config.outer_models) < 2:
        raise ValueError("outer promotion requires at least two unseen revisions")
    tokenizer_hashes = (
        config.tokenizer.tokenizer_json_sha256,
        config.tokenizer.special_tokens_map_sha256,
        config.tokenizer.tokenizer_config_semantic_sha256,
    )
    if any(not SHA256_PATTERN.fullmatch(value) for value in tokenizer_hashes):
        raise ValueError("outer tokenizer contract requires immutable SHA-256 values")
    if config.tokenizer.ignored_config_fields != ("special_tokens_map_file",):
        raise ValueError("outer tokenizer contract may ignore only special_tokens_map_file")
    if any(not COMMIT_PATTERN.fullmatch(model.revision) for model in config.outer_models):
        raise ValueError("outer revisions must be immutable 40-character commit hashes")
    labels = [model.label for model in config.outer_models]
    revisions = [model.revision for model in config.outer_models]
    if len(labels) != len(set(labels)) or len(revisions) != len(set(revisions)):
        raise ValueError("outer labels and immutable revisions must be unique")
    return config


def _best_evaluation(report: Mapping[str, object], arm: str) -> Mapping[str, object]:
    evaluations = report.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError("outer source report has no evaluations")
    candidates = [item for item in evaluations if item.get("arm") == arm]
    if not candidates:
        raise ValueError(f"outer source report has no {arm} evaluation")
    return max(candidates, key=lambda item: float(item["metrics"]["fitness"]))


def select_frozen_schedules(
    active_report: Mapping[str, object],
    source_report: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    selected = (
        ("learned", _best_evaluation(active_report, "learned")),
        ("matched-random", _best_evaluation(active_report, "matched-random")),
        ("local-llm", _best_evaluation(source_report, "local-llm")),
    )
    result = []
    fingerprints: set[str] = set()
    for role, evaluation in selected:
        schedule_payload = evaluation.get("schedule")
        metrics = evaluation.get("metrics")
        if not isinstance(schedule_payload, dict) or not isinstance(metrics, Mapping):
            raise ValueError(f"frozen {role} evaluation is incomplete")
        schedule = Schedule.from_dict(schedule_payload)
        fingerprint = schedule.fingerprint()
        if fingerprint != evaluation.get("schedule_fingerprint"):
            raise ValueError(f"frozen {role} schedule fingerprint changed")
        if fingerprint in fingerprints:
            raise ValueError("outer comparison schedules must be distinct")
        fingerprints.add(fingerprint)
        inner_fitness = float(metrics.get("fitness", math.nan))
        if not math.isfinite(inner_fitness):
            raise ValueError(f"frozen {role} fitness is invalid")
        result.append(
            {
                "role": role,
                "source_schedule_fingerprint": fingerprint,
                "source_schedule": schedule.canonical_dict(),
                "inner_fitness": inner_fitness,
            }
        )
    return tuple(result)


def select_collection_schedules(
    active_report: Mapping[str, object],
) -> tuple[dict[str, object], ...]:
    """Freeze every real active evaluation for revision-diverse collection."""
    evaluations = active_report.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("outer collection source report has no evaluations")
    result: list[dict[str, object]] = []
    fingerprints: set[str] = set()
    for index, evaluation in enumerate(evaluations):
        if not isinstance(evaluation, Mapping):
            raise ValueError("outer collection evaluation must be an object")
        schedule_payload = evaluation.get("schedule")
        metrics = evaluation.get("metrics")
        if not isinstance(schedule_payload, Mapping) or not isinstance(metrics, Mapping):
            raise ValueError("outer collection evaluation is incomplete")
        schedule = Schedule.from_dict(schedule_payload)
        fingerprint = schedule.fingerprint()
        if fingerprint != evaluation.get("schedule_fingerprint"):
            raise ValueError("outer collection schedule fingerprint changed")
        if fingerprint in fingerprints:
            raise ValueError("outer collection schedules must be unique")
        fingerprints.add(fingerprint)
        inner_fitness = float(metrics.get("fitness", math.nan))
        if not math.isfinite(inner_fitness):
            raise ValueError("outer collection fitness is invalid")
        source_arm = str(evaluation.get("arm") or "unknown")
        result.append(
            {
                "role": f"candidate-{index:03d}-{fingerprint[:12]}",
                "source_arm": source_arm,
                "source_schedule_fingerprint": fingerprint,
                "source_schedule": schedule.canonical_dict(),
                "inner_fitness": inner_fitness,
            }
        )
    return tuple(result)


def compare_outer_results(
    revisions: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    if len(revisions) < 2:
        raise ValueError("outer comparison requires at least two revisions")
    per_revision: list[dict[str, object]] = []
    labels: set[str] = set()
    for revision in revisions:
        label = str(revision.get("label") or "")
        candidates = revision.get("candidates")
        if not label or label in labels or not isinstance(candidates, list):
            raise ValueError("outer revision label or candidate set is invalid")
        labels.add(label)
        by_role: dict[str, float] = {}
        for candidate in candidates:
            role = str(candidate.get("role") or "")
            summary = candidate.get("summary")
            if role not in OUTER_ROLES or role in by_role or not isinstance(summary, Mapping):
                raise ValueError("outer candidate roles or summaries are invalid")
            fitness = float(summary.get("median_fitness", math.nan))
            if not math.isfinite(fitness):
                raise ValueError("outer median fitness must be finite")
            by_role[role] = fitness
        if set(by_role) != set(OUTER_ROLES):
            raise ValueError("outer revision must contain all frozen roles")
        baseline = max(by_role["matched-random"], by_role["local-llm"])
        margin = by_role["learned"] - baseline
        per_revision.append(
            {
                "label": label,
                "accepted": margin > 0.0,
                "learned_median_fitness": by_role["learned"],
                "matched_random_median_fitness": by_role["matched-random"],
                "local_llm_median_fitness": by_role["local-llm"],
                "strongest_baseline_median_fitness": baseline,
                "margin": margin,
            }
        )
    revisions_won = sum(bool(item["accepted"]) for item in per_revision)
    accepted = revisions_won == len(per_revision)
    return {
        "accepted": accepted,
        "status": "outer-transfer-proven" if accepted else "outer-transfer-not-proven",
        "revisions_tested": len(per_revision),
        "revisions_won": revisions_won,
        "minimum_margin": min(float(item["margin"]) for item in per_revision),
        "per_revision": per_revision,
    }


def summarize_outer_collection(
    revisions: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    if len(revisions) < 2:
        raise ValueError("outer collection requires at least two revisions")
    expected_roles: set[str] | None = None
    labels: set[str] = set()
    for revision in revisions:
        label = str(revision.get("label") or "")
        candidates = revision.get("candidates")
        if not label or label in labels or not isinstance(candidates, list) or not candidates:
            raise ValueError("outer collection revision is invalid")
        labels.add(label)
        roles: set[str] = set()
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                raise ValueError("outer collection candidate is invalid")
            role = str(candidate.get("role") or "")
            summary = candidate.get("summary")
            if not role or role in roles or not isinstance(summary, Mapping):
                raise ValueError("outer collection candidate role or summary is invalid")
            fitness = float(summary.get("median_fitness", math.nan))
            if not math.isfinite(fitness):
                raise ValueError("outer collection median fitness must be finite")
            roles.add(role)
        if expected_roles is None:
            expected_roles = roles
        elif roles != expected_roles:
            raise ValueError("outer collection must contain the same candidates on every revision")
    candidate_count = len(expected_roles or ())
    return {
        "accepted": False,
        "status": "outer-collection-complete",
        "revisions_tested": len(revisions),
        "candidates_per_revision": candidate_count,
        "candidate_revision_observations": candidate_count * len(revisions),
    }


def _receipt(path: Path) -> dict[str, object]:
    path = _inside_project(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _fp16_equivalent_source_receipt(
    snapshot_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    """Describe a checkpoint using FP16-equivalent tensor payload bytes.

    Pythia's intermediate revisions are serialized as FP32 even though the
    accepted inner evaluator uses an FP16 checkpoint. Normalizing floating
    tensors to two bytes per element keeps the outer size baseline comparable
    without silently treating an on-disk FP32 encoding as a larger model.
    """
    from safetensors import safe_open

    root = Path(project_root).resolve()
    source = (Path(snapshot_path).resolve() / "model.safetensors").resolve()
    try:
        relative_path = source.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"outer source checkpoint escapes project root: {source}") from exc
    if not source.is_file() or source.stat().st_size <= 0:
        raise FileNotFoundError("Pinned outer safetensors source is missing")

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
    with safe_open(source, framework="pt", device="cpu") as handle:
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
    return {
        "size_reference": "fp16-equivalent-tensor-bytes",
        "bytes": sum(normalized_bytes_by_dtype.values()),
        "tensor_count": tensor_count,
        "elements_by_dtype": dict(sorted(elements_by_dtype.items())),
        "normalized_bytes_by_dtype": normalized_bytes_by_dtype,
        "actual_file": {
            "path": relative_path,
            "bytes": source.stat().st_size,
            "sha256": sha256_file(source),
        },
    }


def _resolve_receipt_path(receipt: Mapping[str, object]) -> Path:
    path = _inside_project(Path(str(receipt.get("path") or "")))
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(receipt.get("bytes", -1)):
        raise ValueError(f"outer source receipt byte count changed: {path}")
    if sha256_file(path) != receipt.get("sha256"):
        raise ValueError(f"outer source receipt hash changed: {path}")
    return path


def _snapshot_files(snapshot_path: Path) -> tuple[Path, ...]:
    names = (
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    files = tuple(snapshot_path / name for name in names)
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"outer snapshot is incomplete: {missing}")
    return files


def _download_outer_snapshot(*, model_id: str, model: OuterModel) -> tuple[Path, dict[str, str]]:
    from huggingface_hub import HfApi, snapshot_download

    branch_sha = HfApi().model_info(model_id, revision=model.branch).sha
    if branch_sha != model.revision:
        raise ValueError(
            f"official outer branch {model.branch} moved: expected {model.revision}, got {branch_sha}"
        )
    snapshot_path = (
        PROJECT_ROOT
        / "artifacts"
        / "meta_optimizer"
        / "outer"
        / "snapshots"
        / f"{model.label}-{model.revision[:12]}"
    )
    resolved = Path(
        snapshot_download(
            repo_id=model_id,
            revision=model.revision,
            local_dir=snapshot_path,
            allow_patterns=(
                "config.json",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ),
        )
    ).resolve()
    _snapshot_files(resolved)
    return resolved, {"branch": model.branch, "resolved_commit": branch_sha}


def _verify_shared_tokenizer(
    outer_snapshot: Path,
    source_snapshot: Path,
    contract: TokenizerContract,
) -> dict[str, object]:
    exact = {
        "tokenizer.json": contract.tokenizer_json_sha256,
        "special_tokens_map.json": contract.special_tokens_map_sha256,
    }
    for name, expected in exact.items():
        source_sha = sha256_file(source_snapshot / name)
        outer_sha = sha256_file(outer_snapshot / name)
        if source_sha != expected or outer_sha != expected:
            raise ValueError(
                f"outer checkpoint tokenizer differs from the pinned training evaluator: {name}"
            )

    def semantic_config(path: Path) -> tuple[str, str]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for field in contract.ignored_config_fields:
            payload.pop(field, None)
        return sha256_file(path), content_sha256(payload)

    source_config_sha, source_semantic_sha = semantic_config(
        source_snapshot / "tokenizer_config.json"
    )
    outer_config_sha, outer_semantic_sha = semantic_config(
        outer_snapshot / "tokenizer_config.json"
    )
    if (
        source_semantic_sha != contract.tokenizer_config_semantic_sha256
        or outer_semantic_sha != contract.tokenizer_config_semantic_sha256
    ):
        raise ValueError(
            "outer checkpoint tokenizer differs from the pinned semantic tokenizer_config.json"
        )
    return {
        "semantic_match": True,
        "ignored_config_fields": list(contract.ignored_config_fields),
        "tokenizer_json_sha256": contract.tokenizer_json_sha256,
        "special_tokens_map_sha256": contract.special_tokens_map_sha256,
        "tokenizer_config_semantic_sha256": contract.tokenizer_config_semantic_sha256,
        "tokenizer_config_source_sha256": source_config_sha,
        "tokenizer_config_outer_sha256": outer_config_sha,
    }


def _outer_schedule(
    frozen: Mapping[str, object],
    *,
    model_id: str,
    revision: str,
) -> tuple[Schedule, dict[str, PrecisionSpec]]:
    source = Schedule.from_dict(frozen["source_schedule"])
    assignments = schedule_assignments(source)
    rebound = Schedule(
        schema_version=source.schema_version,
        model_id=model_id,
        model_revision=revision,
        tokenizer_revision=revision,
        target_runtime=source.target_runtime,
        blocks=source.blocks,
    )
    return rebound, assignments


def _node_specs(
    assignments: Mapping[str, PrecisionSpec],
    weight_nodes: Sequence[str],
) -> dict[str, PrecisionSpec]:
    mapping = {name: assignments[node_target_path(name)] for name in weight_nodes}
    covered = {node_target_path(name) for name in weight_nodes}
    if covered != set(pythia_weight_layout()):
        raise ValueError("outer ONNX reference does not expose all 49 Pythia targets")
    return mapping


def _sample_summary(samples: Sequence[Mapping[str, float]]) -> dict[str, float]:
    fitness = [float(sample["fitness"]) for sample in samples]
    speed = [float(sample["tok_per_s"]) for sample in samples]
    kl = [float(sample["kl_divergence"]) for sample in samples]
    return {
        "median_fitness": float(statistics.median(fitness)),
        "min_fitness": min(fitness),
        "max_fitness": max(fitness),
        "median_tok_per_s": float(statistics.median(speed)),
        "min_tok_per_s": min(speed),
        "max_tok_per_s": max(speed),
        "median_kl_divergence": float(statistics.median(kl)),
    }


def run_outer_test(config_path: Path) -> dict[str, Any]:
    _require_reproducible_git_state()
    config_path = _inside_project(config_path)
    outer_config = load_outer_config(config_path)
    tier1_config_path = _inside_project(outer_config.tier1_config_path)
    active_report_path = _inside_project(outer_config.active_report_path)
    output_path = _inside_project(outer_config.output_path)
    before_disk = _disk_guardrail()

    tier1_config = load_tier1_config(tier1_config_path)
    active_verification = verify_report(active_report_path)
    if active_verification.get("evidence_valid") is not True:
        raise ValueError("outer test requires a verified active report")
    if outer_config.mode == "promotion" and active_verification.get("accepted") is not True:
        raise ValueError("outer test requires an accepted inner active report")
    active_report = json.loads(active_report_path.read_text(encoding="utf-8"))
    provenance = active_report.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("inner active report provenance is missing")
    source_report_path = _resolve_receipt_path(provenance["source_report"])
    source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
    frozen = (
        select_frozen_schedules(active_report, source_report)
        if outer_config.mode == "promotion"
        else select_collection_schedules(active_report)
    )

    protocol = _tier0_protocol(tier1_config)
    data_cache_path = _prepare_tier0_data_cache(protocol)
    assets = _prepare_tier0_assets(protocol, data_cache_path=data_cache_path)
    revision_results: list[dict[str, Any]] = []

    for outer_model in outer_config.outer_models:
        snapshot_path, branch_receipt = _download_outer_snapshot(
            model_id=tier1_config.model_id,
            model=outer_model,
        )
        tokenizer_receipts = _verify_shared_tokenizer(
            snapshot_path,
            assets.snapshot_path,
            outer_config.tokenizer,
        )
        reference_path = (
            PROJECT_ROOT
            / "artifacts"
            / "meta_optimizer"
            / "outer"
            / f"{outer_model.label}-{outer_model.revision[:12]}"
            / "reference"
            / "model.onnx"
        )
        reference_audit = ensure_reference_model(
            snapshot_path=snapshot_path,
            model_path=reference_path,
            threads=tier1_config.threads,
        )
        reference_receipt = artifact_receipt(reference_path, project_root=PROJECT_ROOT)
        source_fp16 = _fp16_equivalent_source_receipt(snapshot_path)
        reference_cache_path, reference_cache_manifest = _reference_cache(
            reference_path=reference_path,
            reference_receipt=reference_receipt,
            probe_windows=assets.probe_windows,
            probe_sha256=assets.probe_sha256,
            config=_reference_cache_config(tier1_config),
        )
        weight_nodes = discover_weight_matmuls(
            onnx.load(str(reference_path), load_external_data=False)
        )
        if len(weight_nodes) != 49:
            raise ValueError(f"outer reference exposed {len(weight_nodes)} weights, expected 49")

        candidates: list[dict[str, Any]] = []
        candidate_paths: dict[str, Path] = {}
        for item in frozen:
            schedule, assignments = _outer_schedule(
                item,
                model_id=tier1_config.model_id,
                revision=outer_model.revision,
            )
            specs = _node_specs(assignments, weight_nodes)
            details = ensure_tier1_candidate(
                schedule=schedule,
                node_specs=specs,
                reference_path=reference_path,
                reference_receipt=reference_receipt,
            )
            role = str(item["role"])
            candidate_paths[role] = details["model_path"]
            candidates.append(
                {
                    **item,
                    "outer_schedule_fingerprint": schedule.fingerprint(),
                    "outer_schedule": schedule.canonical_dict(),
                    "artifact": details["artifact"],
                    "artifact_manifest": details["artifact_manifest"],
                    "capability_audit": details["capability_audit"],
                    "node_specs": details["node_specs"],
                    "samples": [],
                }
            )

        reference_samples: list[dict[str, float]] = []
        candidates_by_role = {str(item["role"]): item for item in candidates}
        candidate_roles = tuple(str(item["role"]) for item in frozen)
        measurement_roles = ("reference", *candidate_roles)
        for repeat in range(outer_config.repeats):
            offset = repeat % len(measurement_roles)
            order = measurement_roles[offset:] + measurement_roles[:offset]
            for order_index, role in enumerate(order):
                model_path = reference_path if role == "reference" else candidate_paths[role]
                kl, tok_per_s = _measure_stage1(
                    candidate_path=model_path,
                    reference_cache_path=reference_cache_path,
                    probe_windows=assets.probe_windows,
                    config=tier1_config,
                    measure_speed=True,
                )
                sample = {
                    "repeat": repeat + 1,
                    "order_index": order_index,
                    "kl_divergence": kl,
                    "tok_per_s": tok_per_s,
                }
                if role == "reference":
                    reference_samples.append(sample)
                else:
                    candidates_by_role[role]["samples"].append(sample)
                print(
                    f"outer revision={outer_model.label} repeat={repeat + 1}/{outer_config.repeats} "
                    f"role={role} KL={kl:.9f} short_tok/s={tok_per_s:.3f}",
                    flush=True,
                )

        reference_speed = float(
            statistics.median(sample["tok_per_s"] for sample in reference_samples)
        )
        source_bytes = int(source_fp16["bytes"])
        for candidate in candidates:
            artifact_bytes = int(candidate["artifact"]["total_bytes"])
            for sample in candidate["samples"]:
                sample["artifact_bytes"] = artifact_bytes
                sample["fitness"] = (
                    tier1_config.size_weight * math.log2(source_bytes / artifact_bytes)
                    + tier1_config.speed_weight
                    * math.log2(float(sample["tok_per_s"]) / reference_speed)
                    - tier1_config.kl_weight * float(sample["kl_divergence"])
                )
            candidate["summary"] = _sample_summary(candidate["samples"])

        revision_results.append(
            {
                "label": outer_model.label,
                "branch": outer_model.branch,
                "revision": outer_model.revision,
                "branch_receipt": branch_receipt,
                "snapshot": [_receipt(path) for path in _snapshot_files(snapshot_path)],
                "tokenizer_contract": tokenizer_receipts,
                "source_fp16": source_fp16,
                "reference": {
                    "artifact": reference_receipt,
                    "capability_audit": reference_audit,
                    "logits_cache": _receipt(reference_cache_path),
                    "logits_manifest": reference_cache_manifest,
                    "samples": reference_samples,
                    "median_tok_per_s": reference_speed,
                    "median_kl_divergence": float(
                        statistics.median(sample["kl_divergence"] for sample in reference_samples)
                    ),
                },
                "candidates": candidates,
            }
        )

    comparison = (
        compare_outer_results(revision_results)
        if outer_config.mode == "promotion"
        else summarize_outer_collection(revision_results)
    )
    selection_payload = (
        {
            "frozen_schedules": frozen,
            "frozen_selection_sha256": content_sha256(frozen),
        }
        if outer_config.mode == "promotion"
        else {
            "collection_schedules": frozen,
            "collection_selection_sha256": content_sha256(frozen),
        }
    )
    immutable_payload: dict[str, Any] = {
        "schema_version": 1,
        "milestone": (
            "M6L-cross-revision-outer-test"
            if outer_config.mode == "promotion"
            else "M6L-cross-revision-outer-collection"
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": comparison["status"],
        "provenance": {
            "git_commit": _git_commit(),
            "config": _receipt(config_path),
            "tier1_config": _receipt(tier1_config_path),
            "active_report": _receipt(active_report_path),
            "source_report": _receipt(source_report_path),
        },
        "inner_verification": active_verification,
        "model_id": tier1_config.model_id,
        "probe_sha256": assets.probe_sha256,
        "protocol": {
            "mode": outer_config.mode,
            "repeats_per_role": outer_config.repeats,
            "measurement_order": (
                "rotating-reference-learned-matched-random-local-llm"
                if outer_config.mode == "promotion"
                else "rotating-reference-and-all-frozen-candidates"
            ),
            "primary_statistic": "median-fitness",
            "acceptance": (
                "strict-learned-win-over-both-baselines-on-every-revision"
                if outer_config.mode == "promotion"
                else "non-promotional-verified-training-data-collection"
            ),
            "size_weight": tier1_config.size_weight,
            "speed_weight": tier1_config.speed_weight,
            "kl_weight": tier1_config.kl_weight,
        },
        **selection_payload,
        "revisions": revision_results,
        "comparison": comparison,
        "disk_guardrails": {"before": before_disk, "after": _disk_guardrail()},
    }
    immutable_path = write_content_addressed_json(
        output_path.parent,
        (
            "meta-optimizer-outer-immutable"
            if outer_config.mode == "promotion"
            else "meta-optimizer-outer-collection-immutable"
        ),
        immutable_payload,
    )
    report = {**immutable_payload, "immutable_snapshot": _receipt(immutable_path)}
    write_json_atomic(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the learned SQUEEZE optimizer on unseen model revisions"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = run_outer_test(args.config)
    print(json.dumps({"status": report["status"], "comparison": report["comparison"]}, indent=2))
    if report["status"] == "outer-collection-complete":
        return 0
    return 0 if report["comparison"]["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
