from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tomllib
from typing import Any
import uuid

import numpy as np
import onnx
import torch

from squeeze.baselines.graph import audit_quantized_graph, discover_weight_matmuls
from squeeze.baselines.manifest import (
    canonical_json_bytes,
    content_sha256,
    write_content_addressed_json,
)
from squeeze.baselines.onnx_artifacts import (
    ATTENTION_HEADS,
    HEAD_DIM,
    LAYER_COUNT,
    MODEL_ID,
    MODEL_REVISION,
    _quantize_int4,
    _quantize_int8,
    artifact_receipt,
    ensure_reference_model,
    sha256_file,
)
from squeeze.baselines.runtime import CachedOnnxModel, create_cpu_session
from squeeze.eval.metrics import mean_kl_divergence
from squeeze.eval.tier0 import (
    Tier0Protocol,
    _prepare_tier0_assets,
    _prepare_tier0_data_cache,
    write_json_atomic,
)
from squeeze.genome import Schedule, default_m5_registry, default_pythia_layout
from squeeze.search.one_block import (
    Stage1Measurement,
    run_one_block_search,
    schedule_to_onnx_precisions,
)
from squeeze.search.report import validate_one_block_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "search" / "m5"
REFERENCE_MODEL = PROJECT_ROOT / "artifacts" / "baselines" / "fp32-reference" / "model.onnx"
GIB = 1024**3


@dataclass(frozen=True)
class M5Config:
    schema_version: int
    seed: int
    threads: int
    batch_size: int
    output_path: Path
    lockfile_path: Path
    model_id: str
    model_revision: str
    tokenizer_revision: str
    target_runtime: str
    dataset_id: str
    dataset_config: str
    dataset_revision: str
    dataset_split: str
    probe_samples: int
    probe_sequence_length: int
    size_weight: float
    kl_weight: float
    size_reference: str
    quality_metric: str

    def snapshot(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_path"] = self.output_path.as_posix()
        payload["lockfile_path"] = self.lockfile_path.as_posix()
        return payload


def load_config(path: Path) -> M5Config:
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    model = payload["model"]
    probe = payload["probe"]
    stage1 = payload["stage1"]
    config = M5Config(
        schema_version=int(payload["schema_version"]),
        seed=int(payload["seed"]),
        threads=int(payload["threads"]),
        batch_size=int(payload["batch_size"]),
        output_path=Path(payload["output_path"]),
        lockfile_path=Path(payload["lockfile_path"]),
        model_id=str(model["id"]),
        model_revision=str(model["revision"]),
        tokenizer_revision=str(model["tokenizer_revision"]),
        target_runtime=str(model["target_runtime"]),
        dataset_id=str(probe["dataset_id"]),
        dataset_config=str(probe["dataset_config"]),
        dataset_revision=str(probe["dataset_revision"]),
        dataset_split=str(probe["split"]),
        probe_samples=int(probe["samples"]),
        probe_sequence_length=int(probe["sequence_length"]),
        size_weight=float(stage1["size_weight"]),
        kl_weight=float(stage1["kl_weight"]),
        size_reference=str(stage1["size_reference"]),
        quality_metric=str(stage1["quality_metric"]),
    )
    if config.schema_version != 1:
        raise ValueError("M5 config schema version must be 1")
    if (config.model_id, config.model_revision, config.tokenizer_revision) != (
        MODEL_ID,
        MODEL_REVISION,
        MODEL_REVISION,
    ):
        raise ValueError("M5 config must use the pinned Pythia-160M identity")
    if config.target_runtime != "onnxruntime-cpu":
        raise ValueError("M5 config target runtime must be onnxruntime-cpu")
    if config.dataset_id != "Salesforce/wikitext" or config.dataset_config != "wikitext-2-raw-v1":
        raise ValueError("M5 config must use the pinned WikiText-2 probe")
    if config.dataset_revision != "b08601e04326c79dfdd32d625aee71d232d685c3":
        raise ValueError("M5 config dataset revision is not pinned")
    if config.dataset_split != "train":
        raise ValueError("M5 Stage 1 probe must use the train split")
    if config.probe_samples != 128 or config.probe_sequence_length != 64:
        raise ValueError("M5 requires the frozen 128 by 64 Stage 1 probe")
    if config.size_weight != 1.0 or config.kl_weight != 2.0:
        raise ValueError("M5 Stage 1 weights must remain w_size=1 and w_kl=2")
    if config.threads <= 0 or config.batch_size <= 0:
        raise ValueError("M5 threads and batch size must be positive")
    return config


def _inside_project(path: Path) -> Path:
    root = PROJECT_ROOT.resolve()
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"M5 path escapes the project: {resolved}")
    return resolved


def validate_scoped_git_status(status_output: str) -> None:
    if status_output.strip():
        raise RuntimeError(
            "M5 evidence requires a committed implementation; dirty or untracked runtime scope:\n"
            + status_output.rstrip()
        )


def _require_reproducible_git_state() -> None:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--", "requirements", "squeeze", "tests", "configs"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    validate_scoped_git_status(completed.stdout)


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _directory_size(root: Path) -> int:
    total = 0
    for current, _, files in os.walk(root):
        for filename in files:
            try:
                total += (Path(current) / filename).stat().st_size
            except FileNotFoundError:
                continue
    return total


def _disk_guardrail() -> dict[str, int]:
    project_bytes = _directory_size(PROJECT_ROOT)
    free_bytes = shutil.disk_usage(PROJECT_ROOT).free
    if project_bytes > 100 * GIB:
        raise RuntimeError(f"Project exceeds the 100 GiB budget: {project_bytes} bytes")
    if free_bytes < 50 * GIB:
        raise RuntimeError(f"C: free space is below the 50 GiB guardrail: {free_bytes} bytes")
    return {"project_bytes": project_bytes, "free_bytes": free_bytes}


def _write_canonical_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = canonical_json_bytes(payload)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _source_fp16_receipt(snapshot_path: Path) -> dict[str, Any]:
    from safetensors import safe_open

    source = snapshot_path / "model.safetensors"
    if not source.is_file() or source.stat().st_size <= 0:
        raise FileNotFoundError("Pinned FP16 safetensors source is missing")
    with safe_open(source, framework="pt", device="cpu") as handle:
        dtypes = Counter(str(handle.get_slice(name).get_dtype()) for name in handle.keys())
    if not dtypes.get("F16") or set(dtypes) - {"F16", "U8"}:
        raise ValueError(f"Pinned size reference is not an FP16 checkpoint: {dict(dtypes)}")
    return {
        "path": str(source),
        "bytes": source.stat().st_size,
        "sha256": sha256_file(source),
        "tensor_dtypes": dict(sorted(dtypes.items())),
    }


def _tier0_protocol(config: M5Config) -> Tier0Protocol:
    return replace(
        Tier0Protocol(),
        seed=config.seed,
        torch_threads=config.threads,
        probe_samples=config.probe_samples,
        probe_sequence_length=config.probe_sequence_length,
    )


def _reference_cache(
    *,
    reference_path: Path,
    reference_receipt: dict[str, Any],
    probe_windows: torch.Tensor,
    probe_sha256: str,
    config: M5Config,
) -> tuple[Path, dict[str, Any]]:
    shape = (config.probe_samples, config.probe_sequence_length, 50_304)
    identity = {
        "schema_version": 1,
        "dtype": "float32",
        "probe_sha256": probe_sha256,
        "reference_artifact": reference_receipt,
        "shape": list(shape),
    }
    cache_root = ARTIFACT_ROOT / "reference-logits" / content_sha256(identity)
    data_path = cache_root / "logits.npy"
    manifest_path = cache_root / "manifest.json"
    if data_path.is_file() and manifest_path.is_file():
        try:
            manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes)
            loaded = np.load(data_path, mmap_mode="r")
            valid = (
                manifest_bytes == canonical_json_bytes(manifest)
                and manifest.get("identity") == identity
                and list(loaded.shape) == list(shape)
                and str(loaded.dtype) == "float32"
                and manifest.get("data_bytes") == data_path.stat().st_size
                and manifest.get("data_sha256") == sha256_file(data_path)
            )
            del loaded
        except (OSError, ValueError, json.JSONDecodeError):
            valid = False
        if valid:
            return data_path, manifest
        shutil.rmtree(cache_root)

    cache_root.mkdir(parents=True, exist_ok=True)
    temporary = cache_root / f".logits.{uuid.uuid4().hex}.npy"
    mapped = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
    session = create_cpu_session(str(reference_path), threads=config.threads)
    model = CachedOnnxModel(
        session,
        layer_count=LAYER_COUNT,
        attention_heads=ATTENTION_HEADS,
        head_dim=HEAD_DIM,
    )
    try:
        for start in range(0, config.probe_samples, config.batch_size):
            stop = min(config.probe_samples, start + config.batch_size)
            ids = probe_windows[start:stop].contiguous()
            mask = torch.ones_like(ids)
            mapped[start:stop] = model(input_ids=ids, attention_mask=mask).logits.numpy()
            mapped.flush()
            print(f"Reference logits cached: {stop}/{config.probe_samples}", flush=True)
        del mapped
        os.replace(temporary, data_path)
    finally:
        if "mapped" in locals():
            del mapped
        temporary.unlink(missing_ok=True)
        del model, session
        gc.collect()
    manifest = {
        "schema_version": 1,
        "identity": identity,
        "data_bytes": data_path.stat().st_size,
        "data_sha256": sha256_file(data_path),
    }
    _write_canonical_atomic(manifest_path, manifest)
    return data_path, manifest


def _ensure_candidate(
    *,
    schedule: Schedule,
    onnx_schedule: dict[str, str],
    reference_path: Path,
    reference_receipt: dict[str, Any],
) -> dict[str, Any]:
    build_identity = {
        "schema_version": 1,
        "quantizer": {
            "int4": "onnxruntime-MatMul4BitsQuantizer:block128:symmetric:accuracy4",
            "int8": "onnxruntime-dynamic:QInt8:per-channel",
        },
        "reference_artifact": reference_receipt,
        "schedule": schedule.canonical_dict(),
        "schedule_fingerprint": schedule.fingerprint(),
    }
    build_fingerprint = content_sha256(build_identity)
    candidate_root = ARTIFACT_ROOT / "candidates" / build_fingerprint
    model_path = candidate_root / "model.onnx"
    cache_manifest_path = candidate_root / "build-manifest.json"

    def inspect(*, verify_cached_receipt: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        model = onnx.load(str(model_path), load_external_data=False)
        audit = audit_quantized_graph(model, onnx_schedule)
        artifact = artifact_receipt(model_path, project_root=PROJECT_ROOT)
        if verify_cached_receipt:
            manifest_bytes = cache_manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes)
            if manifest_bytes != canonical_json_bytes(manifest):
                raise ValueError("M5 candidate cache manifest is not canonical JSON")
            if manifest.get("build_identity") != build_identity:
                raise ValueError("M5 candidate cache build identity changed")
            if manifest.get("artifact") != artifact:
                raise ValueError("M5 candidate cache artifact fingerprint changed")
            if manifest.get("capability_audit") != audit:
                raise ValueError("M5 candidate cache capability audit changed")
        return audit, artifact

    try:
        audit, artifact = inspect(verify_cached_receipt=True)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError, onnx.checker.ValidationError):
        if candidate_root.exists():
            shutil.rmtree(candidate_root)
        candidate_root.parent.mkdir(parents=True, exist_ok=True)
        staging = candidate_root.parent / f".{build_fingerprint}.{uuid.uuid4().hex}.building"
        staging.mkdir()
        stage = staging / "stage-int4.onnx"
        int8_nodes = [name for name, precision in onnx_schedule.items() if precision == "int8"]
        root_logger = logging.getLogger()
        previous_level = root_logger.level
        root_logger.setLevel(logging.WARNING)
        try:
            _quantize_int4(reference_path, stage, excluded_nodes=int8_nodes)
            _quantize_int8(stage, staging / "model.onnx", included_nodes=int8_nodes)
            for path in staging.glob("stage-int4.onnx*"):
                path.unlink()
            staging.replace(candidate_root)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        finally:
            root_logger.setLevel(previous_level)
        audit, artifact = inspect(verify_cached_receipt=False)

    manifest_payload = {
        "schema_version": 1,
        "build_identity": build_identity,
        "artifact": artifact,
        "capability_audit": audit,
    }
    _write_canonical_atomic(cache_manifest_path, manifest_payload)
    manifest_path = write_content_addressed_json(
        ARTIFACT_ROOT / "manifests",
        "candidate-manifest",
        manifest_payload,
    )
    return {
        "artifact": artifact,
        "artifact_manifest": {
            "path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(manifest_path),
        },
        "capability_audit": audit,
        "model_path": model_path,
        "onnx_schedule": onnx_schedule,
    }


def _measure_kl(
    *,
    candidate_path: Path,
    reference_cache_path: Path,
    probe_windows: torch.Tensor,
    config: M5Config,
) -> float:
    session = create_cpu_session(str(candidate_path), threads=config.threads)
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"M5 candidate used unexpected providers: {session.get_providers()}")
    model = CachedOnnxModel(
        session,
        layer_count=LAYER_COUNT,
        attention_heads=ATTENTION_HEADS,
        head_dim=HEAD_DIM,
    )
    reference = np.load(reference_cache_path, mmap_mode="r+")
    weighted_kl = 0.0
    token_count = 0
    try:
        for start in range(0, config.probe_samples, config.batch_size):
            stop = min(config.probe_samples, start + config.batch_size)
            ids = probe_windows[start:stop].contiguous()
            mask = torch.ones_like(ids)
            candidate = model(input_ids=ids, attention_mask=mask).logits
            reference_batch = torch.from_numpy(np.asarray(reference[start:stop]))
            batch_tokens = int(mask.sum().item())
            weighted_kl += mean_kl_divergence(reference_batch, candidate, mask.bool()) * batch_tokens
            token_count += batch_tokens
        value = weighted_kl / token_count
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"M5 candidate produced invalid KL: {value}")
        return float(value)
    finally:
        del reference, model, session
        gc.collect()


def run_search(config_path: Path) -> dict[str, Any]:
    config_path = _inside_project(config_path)
    config = load_config(config_path)
    output_path = _inside_project(config.output_path)
    lockfile_path = _inside_project(config.lockfile_path)
    _require_reproducible_git_state()
    if not lockfile_path.is_file():
        raise FileNotFoundError(f"M5 resolved lockfile is missing: {lockfile_path}")
    before_disk = _disk_guardrail()

    protocol = _tier0_protocol(config)
    data_cache = _prepare_tier0_data_cache(protocol)
    assets = _prepare_tier0_assets(protocol, data_cache_path=data_cache)
    reference_audit = ensure_reference_model(
        snapshot_path=assets.snapshot_path,
        model_path=REFERENCE_MODEL,
        threads=config.threads,
    )
    reference_receipt = artifact_receipt(REFERENCE_MODEL, project_root=PROJECT_ROOT)
    source_fp16 = _source_fp16_receipt(assets.snapshot_path)
    reference_cache_path, reference_cache_manifest = _reference_cache(
        reference_path=REFERENCE_MODEL,
        reference_receipt=reference_receipt,
        probe_windows=assets.probe_windows,
        probe_sha256=assets.probe_sha256,
        config=config,
    )
    weight_nodes = discover_weight_matmuls(
        onnx.load(str(REFERENCE_MODEL), load_external_data=False)
    )
    if len(weight_nodes) != 49:
        raise ValueError(f"M5 expected 49 scheduled weight MatMuls, received {len(weight_nodes)}")

    layout = default_pythia_layout()
    registry = default_m5_registry()
    details_by_fingerprint: dict[str, dict[str, Any]] = {}

    def evaluate(schedule: Schedule) -> Stage1Measurement:
        capability = registry.validate(schedule)
        if not capability.valid:
            raise ValueError(f"M5 generated an unsupported schedule: {capability.reason}")
        onnx_schedule = schedule_to_onnx_precisions(schedule, weight_nodes)
        details = _ensure_candidate(
            schedule=schedule,
            onnx_schedule=onnx_schedule,
            reference_path=REFERENCE_MODEL,
            reference_receipt=reference_receipt,
        )
        kl = _measure_kl(
            candidate_path=details["model_path"],
            reference_cache_path=reference_cache_path,
            probe_windows=assets.probe_windows,
            config=config,
        )
        details_by_fingerprint[schedule.fingerprint()] = details
        print(
            f"{schedule.fingerprint()[:12]}: bytes={details['artifact']['total_bytes']} KL={kl:.9f}",
            flush=True,
        )
        return Stage1Measurement(details["artifact"]["total_bytes"], kl)

    result = run_one_block_search(
        layout=layout,
        evaluate=evaluate,
        seed=config.seed,
        size_fp16_bytes=source_fp16["bytes"],
    )
    evaluations = []
    for item in result.evaluations:
        fingerprint = item.schedule.fingerprint()
        details = details_by_fingerprint[fingerprint]
        evaluations.append(
            {
                "protected_block": item.protected_block,
                "schedule": item.schedule.canonical_dict(),
                "schedule_fingerprint": fingerprint,
                "onnx_schedule": details["onnx_schedule"],
                "artifact": details["artifact"],
                "artifact_manifest": details["artifact_manifest"],
                "capability_audit": details["capability_audit"],
                "metrics": {
                    "artifact_bytes": item.measurement.artifact_bytes,
                    "kl_divergence": item.measurement.kl_divergence,
                },
                "fitness": item.fitness,
                "fitness_terms": {
                    "size": math.log2(source_fp16["bytes"] / item.measurement.artifact_bytes),
                    "kl_penalty": -2.0 * item.measurement.kl_divergence,
                },
            }
        )
    sensitivity = sorted(
        evaluations,
        key=lambda item: (item["metrics"]["kl_divergence"], item["protected_block"]),
    )
    immutable_payload = {
        "schema_version": 1,
        "milestone": "M5-one-block-genome-evaluator",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "id": config.model_id,
            "revision": config.model_revision,
            "fingerprint": assets.model_fingerprint,
            "target_runtime": config.target_runtime,
        },
        "dataset": {
            "id": config.dataset_id,
            "config": config.dataset_config,
            "revision": config.dataset_revision,
            "split": config.dataset_split,
        },
        "provenance": {
            "config_snapshot": config.snapshot(),
            "git_commit": _git_commit(),
            "lockfile_sha256": sha256_file(lockfile_path),
            "probe_sha256": assets.probe_sha256,
            "seed": config.seed,
        },
        "reference": {
            "source_fp16_bytes": source_fp16["bytes"],
            "source_fp16": source_fp16,
            "fp32_onnx_artifact": reference_receipt,
            "fp32_capability_audit": reference_audit,
            "logits_cache": {
                "path": reference_cache_path.relative_to(PROJECT_ROOT).as_posix(),
                **reference_cache_manifest,
            },
        },
        "experiment": {
            "candidate_count": 12,
            "evaluation_order": [item["protected_block"] for item in evaluations],
            "fixed_schedule": "output head INT8; exactly one transformer block INT8; remaining blocks INT4",
            "fitness": "log2(actual_fp16_bytes/actual_onnx_bytes) - 2*mean_token_KL",
            "exhaustive_seeded_order": True,
        },
        "evaluations": evaluations,
        "champion": {
            "protected_block": result.champion.protected_block,
            "schedule_fingerprint": result.champion.schedule.fingerprint(),
            "fitness": result.champion.fitness,
        },
        "empirical_sensitivity": {
            "definition": "lower measured KL when protected means more sensitive",
            "ordered_blocks": [item["protected_block"] for item in sensitivity],
            "best_protected_block": sensitivity[0]["protected_block"],
            "champion_matches_best": result.champion.protected_block == sensitivity[0]["protected_block"],
        },
        "disk_guardrails": {
            "before": before_disk,
            "final": _disk_guardrail(),
        },
    }
    validate_one_block_report(immutable_payload)
    immutable_path = write_content_addressed_json(
        output_path.parent,
        "one-block-immutable",
        immutable_payload,
    )
    report = {
        **immutable_payload,
        "immutable_snapshot": {
            "path": immutable_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(immutable_path),
        },
    }
    validate_one_block_report(report)
    write_json_atomic(output_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen SQUEEZE M5 one-block search")
    parser.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_search(args.config)
    print(
        json.dumps(
            {
                "champion": report["champion"],
                "empirical_sensitivity": report["empirical_sensitivity"],
                "output": str(_inside_project(load_config(_inside_project(args.config)).output_path)),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0
