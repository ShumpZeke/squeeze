from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import tomllib
from typing import Any

import numpy as np
import onnx
import torch

from squeeze.baselines.graph import discover_weight_matmuls
from squeeze.baselines.manifest import write_content_addressed_json
from squeeze.baselines.onnx_artifacts import (
    ATTENTION_HEADS,
    HEAD_DIM,
    LAYER_COUNT,
    artifact_receipt,
    ensure_reference_model,
    sha256_file,
    validate_cached_model,
)
from squeeze.baselines.pipeline import BaselineProtocol, _measure_variant
from squeeze.baselines.runtime import CachedOnnxModel, create_cpu_session, create_cuda_session
from squeeze.eval.data import build_fixed_windows, fingerprint_token_tensor
from squeeze.eval.metrics import mean_kl_divergence
from squeeze.eval.tier0 import (
    TIER0_MODEL_ID,
    TIER0_MODEL_REVISION,
    WIKITEXT_CONFIG,
    WIKITEXT_ID,
    WIKITEXT_REVISION,
    Tier0Protocol,
    _prepare_tier0_assets,
    _prepare_tier0_data_cache,
    tokenize_text_rows,
    write_json_atomic,
)
from squeeze.genome import Schedule
from squeeze.search.engine import CandidateMetrics, SearchProtocol, run_evolution
from squeeze.search.pipeline import (
    PROJECT_ROOT,
    REFERENCE_MODEL,
    _disk_guardrail,
    _reference_cache,
    _source_fp16_receipt,
)
from squeeze.search.proposer import LMStudioProposer
from squeeze.search.tier1 import (
    INT4_128,
    INT4_256,
    INT8,
    PrecisionSpec,
    full_fitness,
    schedule_to_node_specs,
    seeded_schedules,
)
from squeeze.search.tier1_artifacts import ensure_tier1_candidate
from squeeze.search.tier1_report import validate_tier1_report


@dataclass(frozen=True)
class Tier1Config:
    schema_version: int
    smoke_mode: bool
    seed: int
    threads: int
    batch_size: int
    output_path: Path
    checkpoint_path: Path
    lockfile_path: Path
    model_id: str
    model_revision: str
    tokenizer_revision: str
    target_runtime: str
    dataset_id: str
    dataset_config: str
    dataset_revision: str
    fitness_probe_split: str
    fitness_probe_samples: int
    fitness_probe_sequence_length: int
    heldout_split: str
    heldout_seed: int
    heldout_probe_samples: int
    heldout_probe_sequence_length: int
    heldout_interval: int
    heldout_max_relative_divergence: float
    generations: int
    islands: int
    elites_per_island: int
    compression_bucket_width: float
    speed_bucket_width: float
    size_weight: float
    speed_weight: float
    kl_weight: float
    decode_prompt_tokens: int
    decode_new_tokens: int
    decode_warmups: int
    stage2_frontier_candidates: int
    max_perplexity_degradation_percent: float
    max_peak_ram_bytes: int
    local_llm_endpoint: str
    local_llm_model: str
    local_llm_timeout_seconds: float
    watchdog_stale_after_seconds: float
    watchdog_maximum_restarts: int
    smoke_generations: int
    smoke_fitness_probe_samples: int
    smoke_heldout_probe_samples: int
    smoke_decode_new_tokens: int
    smoke_stage2_frontier_candidates: int

    def snapshot(self) -> dict[str, Any]:
        payload = asdict(self)
        for name in ("output_path", "checkpoint_path", "lockfile_path"):
            payload[name] = getattr(self, name).as_posix()
        return payload

    def smoke(self) -> "Tier1Config":
        return replace(
            self,
            smoke_mode=True,
            generations=self.smoke_generations,
            fitness_probe_samples=self.smoke_fitness_probe_samples,
            heldout_probe_samples=self.smoke_heldout_probe_samples,
            decode_new_tokens=self.smoke_decode_new_tokens,
            stage2_frontier_candidates=self.smoke_stage2_frontier_candidates,
            output_path=Path("reports/tier1-smoke.json"),
            checkpoint_path=Path("checkpoints/tier1-pythia-160m-smoke.json"),
        )


def load_tier1_config(path: Path) -> Tier1Config:
    payload = tomllib.loads(path.read_text(encoding="utf-8"))
    model = payload["model"]
    fitness = payload["fitness_probe"]
    heldout = payload["heldout_probe"]
    search = payload["search"]
    stage1 = payload["stage1"]
    stage2 = payload["stage2"]
    local_llm = payload["local_llm"]
    watchdog = payload["watchdog"]
    smoke = payload["smoke"]
    config = Tier1Config(
        schema_version=int(payload["schema_version"]),
        smoke_mode=False,
        seed=int(payload["seed"]),
        threads=int(payload["threads"]),
        batch_size=int(payload["batch_size"]),
        output_path=Path(payload["output_path"]),
        checkpoint_path=Path(payload["checkpoint_path"]),
        lockfile_path=Path(payload["lockfile_path"]),
        model_id=str(model["id"]),
        model_revision=str(model["revision"]),
        tokenizer_revision=str(model["tokenizer_revision"]),
        target_runtime=str(model["target_runtime"]),
        dataset_id=str(fitness["dataset_id"]),
        dataset_config=str(fitness["dataset_config"]),
        dataset_revision=str(fitness["dataset_revision"]),
        fitness_probe_split=str(fitness["split"]),
        fitness_probe_samples=int(fitness["samples"]),
        fitness_probe_sequence_length=int(fitness["sequence_length"]),
        heldout_split=str(heldout["split"]),
        heldout_seed=int(heldout["seed"]),
        heldout_probe_samples=int(heldout["samples"]),
        heldout_probe_sequence_length=int(heldout["sequence_length"]),
        heldout_interval=int(heldout["interval_generations"]),
        heldout_max_relative_divergence=float(heldout["max_relative_divergence"]),
        generations=int(search["generations"]),
        islands=int(search["islands"]),
        elites_per_island=int(search["elites_per_island"]),
        compression_bucket_width=float(search["compression_bucket_width"]),
        speed_bucket_width=float(search["speed_bucket_width"]),
        size_weight=float(stage1["size_weight"]),
        speed_weight=float(stage1["speed_weight"]),
        kl_weight=float(stage1["kl_weight"]),
        decode_prompt_tokens=int(stage1["decode_prompt_tokens"]),
        decode_new_tokens=int(stage1["decode_new_tokens"]),
        decode_warmups=int(stage1["decode_warmups"]),
        stage2_frontier_candidates=int(stage2["frontier_candidates"]),
        max_perplexity_degradation_percent=float(stage2["max_perplexity_degradation_percent"]),
        max_peak_ram_bytes=int(stage2["max_peak_ram_bytes"]),
        local_llm_endpoint=str(local_llm["endpoint"]),
        local_llm_model=str(local_llm["model"]),
        local_llm_timeout_seconds=float(local_llm["timeout_seconds"]),
        watchdog_stale_after_seconds=float(watchdog["stale_after_seconds"]),
        watchdog_maximum_restarts=int(watchdog["maximum_restarts"]),
        smoke_generations=int(smoke["generations"]),
        smoke_fitness_probe_samples=int(smoke["fitness_probe_samples"]),
        smoke_heldout_probe_samples=int(smoke["heldout_probe_samples"]),
        smoke_decode_new_tokens=int(smoke["decode_new_tokens"]),
        smoke_stage2_frontier_candidates=int(smoke["stage2_frontier_candidates"]),
    )
    if config.schema_version != 1:
        raise ValueError("Tier 1 config schema version must be 1")
    if (config.model_id, config.model_revision, config.tokenizer_revision) != (
        TIER0_MODEL_ID,
        TIER0_MODEL_REVISION,
        TIER0_MODEL_REVISION,
    ):
        raise ValueError("Tier 1 model identity is not pinned Pythia-160M")
    if config.target_runtime != "onnxruntime-cpu":
        raise ValueError("Tier 1 target runtime must be onnxruntime-cpu")
    if (
        config.dataset_id != WIKITEXT_ID
        or config.dataset_config != WIKITEXT_CONFIG
        or config.dataset_revision != WIKITEXT_REVISION
        or config.fitness_probe_split != "train"
        or config.heldout_split != "validation"
    ):
        raise ValueError("Tier 1 fitness/heldout dataset contract changed")
    if config.size_weight != 1.0 or config.speed_weight != 0.5 or config.kl_weight != 2.0:
        raise ValueError("Tier 1 Stage 1 weights must remain 1.0, 0.5, and 2.0")
    if config.islands < 2 or config.heldout_interval != 10:
        raise ValueError("Tier 1 requires at least two islands and generation-10 heldout checks")
    if config.max_perplexity_degradation_percent != 10.0:
        raise ValueError("Tier 1 Stage 2 perplexity hard-reject threshold must remain 10 percent")
    if config.max_peak_ram_bytes != 8 * 1024**3:
        raise ValueError("Tier 1 Stage 2 RAM budget must remain the 8 GiB target class")
    for value in (
        config.threads,
        config.batch_size,
        config.fitness_probe_samples,
        config.heldout_probe_samples,
        config.generations,
        config.decode_new_tokens,
        config.stage2_frontier_candidates,
    ):
        if value <= 0:
            raise ValueError("Tier 1 positive config field is invalid")
    return config


def _inside_project(path: Path) -> Path:
    root = PROJECT_ROOT.resolve()
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError(f"Tier 1 path escapes or aliases the project root: {resolved}")
    return resolved


def validate_scoped_git_status(status_output: str) -> None:
    if status_output.strip():
        raise RuntimeError(
            "Tier 1 evidence requires a committed implementation; dirty or untracked runtime scope:\n"
            + status_output.rstrip()
        )


def resolve_resume_mode(*, requested: bool, checkpoint_path: Path) -> bool:
    return requested and checkpoint_path.is_file()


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
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _tier0_protocol(config: Tier1Config) -> Tier0Protocol:
    base = Tier0Protocol.smoke_test() if config.smoke_mode else Tier0Protocol()
    return replace(
        base,
        seed=config.seed,
        torch_threads=config.threads,
        probe_samples=config.fitness_probe_samples,
        probe_sequence_length=config.fitness_probe_sequence_length,
    )


def _heldout_cache_path(config: Tier1Config) -> Path:
    identity = json.dumps(
        {
            "dataset": config.dataset_id,
            "config": config.dataset_config,
            "revision": config.dataset_revision,
            "split": config.heldout_split,
            "seed": config.heldout_seed,
            "samples": config.heldout_probe_samples,
            "sequence_length": config.heldout_probe_sequence_length,
            "tokenizer_revision": config.tokenizer_revision,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return PROJECT_ROOT / "artifacts" / "search" / "tier1" / "probes" / (
        hashlib.sha256(identity).hexdigest() + ".pt"
    )


def _prepare_heldout_probe(config: Tier1Config, tokenizer: Any) -> tuple[torch.Tensor, str]:
    path = _heldout_cache_path(config)
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        windows = payload.get("windows")
        if not isinstance(windows, torch.Tensor):
            raise ValueError("Tier 1 heldout probe cache is corrupt")
        actual = fingerprint_token_tensor(windows, payload["identity"])
        if actual != payload.get("sha256"):
            raise ValueError("Tier 1 heldout probe cache fingerprint changed")
        return windows, actual

    from datasets import load_dataset

    split = load_dataset(
        config.dataset_id,
        config.dataset_config,
        revision=config.dataset_revision,
        split=config.heldout_split,
    )
    token_ids = tokenize_text_rows(list(split["text"]), tokenizer)
    windows = build_fixed_windows(
        token_ids,
        sample_count=config.heldout_probe_samples,
        sequence_length=config.heldout_probe_sequence_length,
        seed=config.heldout_seed,
    )
    identity = {
        "dataset": config.dataset_id,
        "config": config.dataset_config,
        "revision": config.dataset_revision,
        "split": config.heldout_split,
        "seed": config.heldout_seed,
        "samples": config.heldout_probe_samples,
        "sequence_length": config.heldout_probe_sequence_length,
        "tokenizer_revision": config.tokenizer_revision,
    }
    sha256 = fingerprint_token_tensor(windows, identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        torch.save({"schema_version": 1, "identity": identity, "windows": windows, "sha256": sha256}, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return windows, sha256


def _reference_cache_config(config: Tier1Config, *, heldout: bool = False) -> Any:
    samples = config.heldout_probe_samples if heldout else config.fitness_probe_samples
    sequence = (
        config.heldout_probe_sequence_length
        if heldout
        else config.fitness_probe_sequence_length
    )
    return type(
        "ReferenceCacheConfig",
        (),
        {
            "probe_samples": samples,
            "probe_sequence_length": sequence,
            "batch_size": config.batch_size,
            "threads": config.threads,
        },
    )()


def _load_or_measure_stage1_reference(
    *,
    path: Path,
    identity: dict[str, Any],
    measure: Any,
) -> dict[str, Any]:
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Tier 1 Stage 1 reference-speed cache is unreadable") from exc
        if payload.get("schema_version") != 1 or payload.get("identity") != identity:
            raise ValueError("Tier 1 Stage 1 reference-speed cache identity changed")
        metrics = payload.get("metrics", {})
        if (
            not isinstance(metrics.get("kl_divergence"), (int, float))
            or not math.isfinite(metrics["kl_divergence"])
            or not isinstance(metrics.get("tok_per_s"), (int, float))
            or not math.isfinite(metrics["tok_per_s"])
            or metrics["tok_per_s"] <= 0
        ):
            raise ValueError("Tier 1 Stage 1 reference-speed cache metrics are invalid")
        return payload

    kl, tok_per_s = measure()
    payload = {
        "schema_version": 1,
        "identity": identity,
        "metrics": {"kl_divergence": kl, "tok_per_s": tok_per_s},
    }
    write_json_atomic(path, payload)
    return payload


def _measure_stage1(
    *,
    candidate_path: Path,
    reference_cache_path: Path,
    probe_windows: torch.Tensor,
    config: Tier1Config,
    measure_speed: bool,
) -> tuple[float, float]:
    session = create_cuda_session(str(candidate_path), threads=config.threads)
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
        for start in range(0, probe_windows.shape[0], config.batch_size):
            stop = min(probe_windows.shape[0], start + config.batch_size)
            ids = probe_windows[start:stop].contiguous()
            mask = torch.ones_like(ids)
            candidate = model(input_ids=ids, attention_mask=mask).logits
            reference_batch = torch.from_numpy(np.asarray(reference[start:stop]))
            tokens = int(mask.sum().item())
            weighted_kl += mean_kl_divergence(reference_batch, candidate, mask.bool()) * tokens
            token_count += tokens
        kl = weighted_kl / token_count
        if not math.isfinite(kl) or kl < 0:
            raise ValueError(f"Tier 1 candidate returned invalid KL: {kl}")

    finally:
        del reference, model, session
        gc.collect()

    tok_per_s = 0.0
    if measure_speed:
        # CUDA MatMulNBits supports the fixed-sequence KL workload, but ORT
        # 1.20.1 rejects block-256 cached one-token decode. Speed is also a
        # target-CPU signal, so measure it through the real CPU kernel path.
        speed_session = create_cpu_session(str(candidate_path), threads=config.threads)
        speed_model = CachedOnnxModel(
            speed_session,
            layer_count=LAYER_COUNT,
            attention_heads=ATTENTION_HEADS,
            head_dim=HEAD_DIM,
        )
        try:
            prompt = probe_windows[:1, : config.decode_prompt_tokens].contiguous()
            mask = torch.ones_like(prompt)
            for _ in range(config.decode_warmups):
                speed_model.generate(
                    input_ids=prompt,
                    attention_mask=mask,
                    max_new_tokens=min(4, config.decode_new_tokens),
                    do_sample=False,
                    use_cache=True,
                )
            started = time.perf_counter()
            speed_model.generate(
                input_ids=prompt,
                attention_mask=mask,
                max_new_tokens=config.decode_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            elapsed = time.perf_counter() - started
            if elapsed <= 0:
                raise ValueError("Tier 1 speed clock did not advance")
            tok_per_s = config.decode_new_tokens / elapsed
        finally:
            del speed_model, speed_session
            gc.collect()
    return float(kl), float(tok_per_s)


def _profile_stage1_provider_placement(candidate_path: Path, *, threads: int) -> dict[str, Any]:
    prefix = str(Path(tempfile.gettempdir()) / "squeeze-tier1-stage1")
    session = create_cuda_session(
        str(candidate_path),
        threads=threads,
        enable_profiling=True,
        profile_file_prefix=prefix,
    )
    model = CachedOnnxModel(
        session,
        layer_count=LAYER_COUNT,
        attention_heads=ATTENTION_HEADS,
        head_dim=HEAD_DIM,
    )
    configured_providers = session.get_providers()
    try:
        ids = torch.ones((1, 4), dtype=torch.int64)
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
        profile_path = Path(session.end_profiling())
        try:
            events = json.loads(profile_path.read_text(encoding="utf-8"))
        finally:
            profile_path.unlink(missing_ok=True)
    finally:
        del model, session
        gc.collect()

    provider_counts: dict[str, int] = {}
    scheduled_counts: dict[str, int] = {}
    for event in events:
        args = event.get("args", {})
        provider = args.get("provider")
        operator = args.get("op_name")
        if not isinstance(provider, str):
            continue
        provider_counts[provider] = provider_counts.get(provider, 0) + 1
        if operator in {"MatMulNBits", "MatMulInteger", "DynamicQuantizeMatMul"}:
            key = f"{provider}:{operator}"
            scheduled_counts[key] = scheduled_counts.get(key, 0) + 1
    scheduled_total = sum(scheduled_counts.values())
    cuda_quantized = sum(
        count for key, count in scheduled_counts.items() if key.startswith("CUDAExecutionProvider:")
    )
    if scheduled_total != 49 or cuda_quantized <= 0:
        raise RuntimeError(
            "Stage 1 provider profile did not place the 49 scheduled operators with CUDA work"
        )
    return {
        "accepted": True,
        "configured_providers": configured_providers,
        "provider_event_counts": dict(sorted(provider_counts.items())),
        "scheduled_operator_counts": dict(sorted(scheduled_counts.items())),
        "scheduled_operator_total": scheduled_total,
        "cuda_quantized_operator_count": cuda_quantized,
    }


def _baseline_protocol(config: Tier1Config) -> BaselineProtocol:
    base = BaselineProtocol.smoke_test() if config.smoke_mode else BaselineProtocol()
    return replace(
        base,
        seed=config.seed,
        threads=config.threads,
        probe_samples=config.fitness_probe_samples,
        probe_sequence_length=config.fitness_probe_sequence_length,
    )


def run_tier1(
    *,
    config_path: Path,
    resume: bool,
    smoke: bool,
) -> dict[str, Any]:
    config_path = _inside_project(config_path)
    config = load_tier1_config(config_path)
    if smoke:
        config = config.smoke()
    output_path = _inside_project(config.output_path)
    checkpoint_path = _inside_project(config.checkpoint_path)
    resume_existing = resolve_resume_mode(requested=resume, checkpoint_path=checkpoint_path)
    lockfile_path = _inside_project(config.lockfile_path)
    _require_reproducible_git_state()
    if not lockfile_path.is_file():
        raise FileNotFoundError(f"Tier 1 lockfile is missing: {lockfile_path}")
    before_disk = _disk_guardrail()

    proposer = LMStudioProposer(
        endpoint=config.local_llm_endpoint,
        model=config.local_llm_model,
        timeout_seconds=config.local_llm_timeout_seconds,
    )
    proposer_health = proposer.health()

    tier0_protocol = _tier0_protocol(config)
    data_cache = _prepare_tier0_data_cache(tier0_protocol)
    assets = _prepare_tier0_assets(tier0_protocol, data_cache_path=data_cache)
    reference_audit = ensure_reference_model(
        snapshot_path=assets.snapshot_path,
        model_path=REFERENCE_MODEL,
        threads=config.threads,
    )
    reference_receipt = artifact_receipt(REFERENCE_MODEL, project_root=PROJECT_ROOT)
    source_fp16 = _source_fp16_receipt(assets.snapshot_path)
    fitness_reference_cache, fitness_cache_manifest = _reference_cache(
        reference_path=REFERENCE_MODEL,
        reference_receipt=reference_receipt,
        probe_windows=assets.probe_windows,
        probe_sha256=assets.probe_sha256,
        config=_reference_cache_config(config),
    )
    heldout_windows, heldout_sha256 = _prepare_heldout_probe(config, assets.tokenizer)
    heldout_reference_cache, heldout_cache_manifest = _reference_cache(
        reference_path=REFERENCE_MODEL,
        reference_receipt=reference_receipt,
        probe_windows=heldout_windows,
        probe_sha256=heldout_sha256,
        config=_reference_cache_config(config, heldout=True),
    )
    stage1_reference_identity = {
        "reference_artifact": reference_receipt,
        "probe_sha256": assets.probe_sha256,
        "threads": config.threads,
        "decode_prompt_tokens": config.decode_prompt_tokens,
        "decode_new_tokens": config.decode_new_tokens,
        "decode_warmups": config.decode_warmups,
        "execution": "KL:CUDAExecutionProvider;decode:CPUExecutionProvider",
    }
    stage1_reference_key = hashlib.sha256(
        json.dumps(stage1_reference_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stage1_reference_path = (
        PROJECT_ROOT
        / "artifacts"
        / "search"
        / "tier1"
        / "reference-speed"
        / f"{stage1_reference_key}.json"
    )
    stage1_reference_payload = _load_or_measure_stage1_reference(
        path=stage1_reference_path,
        identity=stage1_reference_identity,
        measure=lambda: _measure_stage1(
            candidate_path=REFERENCE_MODEL,
            reference_cache_path=fitness_reference_cache,
            probe_windows=assets.probe_windows,
            config=config,
            measure_speed=True,
        ),
    )
    reference_stage1_kl = float(stage1_reference_payload["metrics"]["kl_divergence"])
    reference_stage1_tok_per_s = float(stage1_reference_payload["metrics"]["tok_per_s"])
    if reference_stage1_tok_per_s <= 0:
        raise RuntimeError("Tier 1 FP32 CUDA speed reference is invalid")
    weight_nodes = discover_weight_matmuls(
        onnx.load(str(REFERENCE_MODEL), load_external_data=False)
    )
    if len(weight_nodes) != 49:
        raise ValueError(f"Tier 1 expected 49 scheduled weight nodes, received {len(weight_nodes)}")
    baseline_report_path = PROJECT_ROOT / "reports" / "baselines.json"
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    baseline_report_receipt = {
        "path": baseline_report_path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": baseline_report_path.stat().st_size,
        "sha256": sha256_file(baseline_report_path),
    }
    fp32_baseline = next(
        item for item in baseline_report["results"] if item["variant_id"] == "fp32-reference"
    )
    uniform4 = next(
        item for item in baseline_report["results"] if item["variant_id"] == "uniform-int4"
    )
    evaluation_identity_components = {
                "config": config.snapshot(),
                "source_fp16_sha256": source_fp16["sha256"],
                "reference_artifact": reference_receipt,
                "fitness_probe_sha256": assets.probe_sha256,
                "fitness_logits_sha256": fitness_cache_manifest["data_sha256"],
                "heldout_probe_sha256": heldout_sha256,
                "heldout_logits_sha256": heldout_cache_manifest["data_sha256"],
                "stage1_reference_sha256": sha256_file(stage1_reference_path),
                "stage1_execution": "KL:CUDAExecutionProvider;decode:CPUExecutionProvider",
                "fitness_weights": {
                    "size": config.size_weight,
                    "speed": config.speed_weight,
                    "kl": config.kl_weight,
                },
                "committed_baseline_report": baseline_report_receipt,
            }
    evaluation_identity = hashlib.sha256(
        json.dumps(
            evaluation_identity_components,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    details_by_fingerprint: dict[str, dict[str, Any]] = {}

    def ensure(schedule: Schedule) -> dict[str, Any]:
        fingerprint = schedule.fingerprint()
        details = details_by_fingerprint.get(fingerprint)
        if details is None:
            node_specs = schedule_to_node_specs(schedule, weight_nodes)
            details = ensure_tier1_candidate(
                schedule=schedule,
                node_specs=node_specs,
                reference_path=REFERENCE_MODEL,
                reference_receipt=reference_receipt,
            )
            details_by_fingerprint[fingerprint] = details
        return details

    def evaluate(schedule: Schedule) -> CandidateMetrics:
        details = ensure(schedule)
        kl, tok_per_s = _measure_stage1(
            candidate_path=details["model_path"],
            reference_cache_path=fitness_reference_cache,
            probe_windows=assets.probe_windows,
            config=config,
            measure_speed=True,
        )
        artifact_bytes = details["artifact"]["total_bytes"]
        fitness = (
            config.size_weight * math.log2(source_fp16["bytes"] / artifact_bytes)
            + config.speed_weight * math.log2(tok_per_s / reference_stage1_tok_per_s)
            - config.kl_weight * kl
        )
        print(
            f"candidate={schedule.fingerprint()[:12]} bytes={artifact_bytes} "
            f"KL={kl:.9f} short_tok/s={tok_per_s:.3f} F1={fitness:.9f}",
            flush=True,
        )
        return CandidateMetrics(artifact_bytes, kl, tok_per_s, fitness)

    def evaluate_heldout(schedule: Schedule) -> float:
        details = ensure(schedule)
        kl, _ = _measure_stage1(
            candidate_path=details["model_path"],
            reference_cache_path=heldout_reference_cache,
            probe_windows=heldout_windows,
            config=config,
            measure_speed=False,
        )
        return kl

    protocol = SearchProtocol(
        seed=config.seed,
        generations=config.generations,
        island_count=config.islands,
        elites_per_island=config.elites_per_island,
        heldout_interval=config.heldout_interval,
        evaluation_identity=evaluation_identity,
        size_reference_bytes=source_fp16["bytes"],
        heldout_max_relative_divergence=config.heldout_max_relative_divergence,
        compression_bucket_width=config.compression_bucket_width,
        speed_bucket_width=config.speed_bucket_width,
    )
    search = run_evolution(
        protocol=protocol,
        seeds=seeded_schedules(),
        evaluate=evaluate,
        evaluate_heldout=evaluate_heldout,
        proposer=proposer,
        checkpoint_path=checkpoint_path,
        resume=resume_existing,
    )

    evaluations = []
    for item in search.evaluated:
        details = ensure(item.schedule)
        evaluations.append(
            {
                "schedule": item.schedule.canonical_dict(),
                "schedule_fingerprint": item.fingerprint,
                "arm": item.arm,
                "parent_fingerprint": item.parent_fingerprint,
                "metrics": asdict(item.metrics),
                "artifact": details["artifact"],
                "artifact_manifest": details["artifact_manifest"],
                "capability_audit": details["capability_audit"],
                "node_specs": details["node_specs"],
            }
        )

    dominance = [
        item
        for item in evaluations
        if len(set(item["node_specs"].values())) > 1
        and item["metrics"]["artifact_bytes"] <= uniform4["artifact"]["total_bytes"]
        and item["metrics"]["kl_divergence"] <= uniform4["metrics"]["kl_divergence"]
        and (
            item["metrics"]["artifact_bytes"] < uniform4["artifact"]["total_bytes"]
            or item["metrics"]["kl_divergence"] < uniform4["metrics"]["kl_divergence"]
        )
    ]
    if not dominance:
        raise RuntimeError("Tier 1 search did not find a non-uniform schedule that dominates uniform INT4")

    archive_fingerprints = {entry.fingerprint for entry in search.archive.entries()}
    archive_candidates = [item for item in search.evaluated if item.fingerprint in archive_fingerprints]
    promotion_order = [
        search.champion,
        max(dominance, key=lambda item: (item["metrics"]["fitness"], item["schedule_fingerprint"])),
        min(archive_candidates, key=lambda item: (item.metrics.kl_divergence, item.fingerprint)),
    ]
    promotion_order.extend(sorted(
        archive_candidates,
        key=lambda item: (item.metrics.fitness, item.fingerprint),
        reverse=True,
    ))
    frontier = []
    promoted_fingerprints: set[str] = set()
    for item in promotion_order:
        fingerprint = item["schedule_fingerprint"] if isinstance(item, dict) else item.fingerprint
        if fingerprint in promoted_fingerprints:
            continue
        promoted_fingerprints.add(fingerprint)
        frontier.append(
            next(candidate for candidate in search.evaluated if candidate.fingerprint == fingerprint)
        )
        if len(frontier) == config.stage2_frontier_candidates:
            break
    if len(frontier) != config.stage2_frontier_candidates:
        raise RuntimeError("Tier 1 Stage 2 could not select the configured number of distinct candidates")
    baseline_protocol = _baseline_protocol(config)
    stage2 = []
    for item in frontier:
        details = ensure(item.schedule)
        print(f"Stage 2 frontier evaluation: {item.fingerprint[:12]}", flush=True)
        metrics, measurement_details = _measure_variant(
            reference_path=REFERENCE_MODEL,
            candidate_path=details["model_path"],
            ppl_windows=assets.ppl_windows,
            probe_windows=assets.probe_windows,
            protocol=baseline_protocol,
        )
        runtime = {
            "accepted": True,
            **validate_cached_model(details["model_path"], threads=config.threads),
        }
        computed = full_fitness(
            source_bytes=source_fp16["bytes"],
            artifact_bytes=details["artifact"]["total_bytes"],
            candidate_tok_per_s=metrics["tok_per_s"],
            reference_tok_per_s=fp32_baseline["metrics"]["tok_per_s"],
            kl_divergence=metrics["kl_divergence"],
            candidate_perplexity=metrics["perplexity"],
            reference_perplexity=fp32_baseline["metrics"]["perplexity"],
            peak_ram_bytes=metrics["peak_ram_bytes"],
            max_peak_ram_bytes=config.max_peak_ram_bytes,
            runtime_valid=runtime.get("accepted") is True,
        )
        stage2.append(
            {
                "schedule_fingerprint": item.fingerprint,
                "metrics": metrics,
                "details": measurement_details,
                "runtime": runtime,
                "full_fitness": {
                    "fitness": "-inf" if computed.hard_rejected else computed.fitness,
                    "size_term": computed.size_term,
                    "speed_term": computed.speed_term,
                    "kl_term": computed.kl_term,
                    "perplexity_penalty": computed.perplexity_penalty,
                    "perplexity_degradation_percent": computed.perplexity_degradation_percent,
                    "hard_rejected": computed.hard_rejected,
                    "rejection_reasons": list(computed.rejection_reasons),
                },
            }
        )

    stage2_by_fingerprint = {item["schedule_fingerprint"]: item for item in stage2}
    dominance_fingerprints = {item["schedule_fingerprint"] for item in dominance}
    accepted_dominators = [
        item
        for item in stage2
        if item["schedule_fingerprint"] in dominance_fingerprints
        and not item["full_fitness"]["hard_rejected"]
    ]
    if not accepted_dominators:
        rejected = {
            item["schedule_fingerprint"]: item["full_fitness"]
            for item in stage2
        }
        raise RuntimeError(
            "Tier 1 Stage 2 hard-rejected every promoted committed-baseline dominator: "
            + json.dumps(rejected, sort_keys=True)
        )
    final_champion = max(
        accepted_dominators,
        key=lambda item: (item["full_fitness"]["fitness"], item["schedule_fingerprint"]),
    )
    final_champion_evaluation = next(
        item for item in evaluations
        if item["schedule_fingerprint"] == final_champion["schedule_fingerprint"]
    )
    final_champion_search_item = next(
        item for item in search.evaluated
        if item.fingerprint == final_champion["schedule_fingerprint"]
    )
    stage1_provider_audit = _profile_stage1_provider_placement(
        ensure(final_champion_search_item.schedule)["model_path"],
        threads=config.threads,
    )
    stage2_archive = [
        {
            "schedule_fingerprint": fingerprint,
            "validation_status": (
                "provisional"
                if fingerprint not in stage2_by_fingerprint
                else "hard-rejected"
                if stage2_by_fingerprint[fingerprint]["full_fitness"]["hard_rejected"]
                else "accepted"
            ),
        }
        for fingerprint in sorted(archive_fingerprints)
    ]

    provenance = {
        "config_snapshot": config.snapshot(),
        "git_commit": _git_commit(),
        "lockfile_sha256": sha256_file(lockfile_path),
        "probe_sha256": assets.probe_sha256,
        "seed": config.seed,
    }
    immutable_payload = {
        "schema_version": 1,
        "milestone": "M6-tier1-whole-model-search",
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
            "fitness_split": config.fitness_probe_split,
            "heldout_split": config.heldout_split,
        },
        "provenance": provenance,
        "evaluation_identity": evaluation_identity,
        "evaluation_identity_components": evaluation_identity_components,
        "reference": {
            "source_fp16": source_fp16,
            "stage1_fp32_target_cpu": {
                "kl_divergence": reference_stage1_kl,
                "tok_per_s": reference_stage1_tok_per_s,
                "cache": {
                    "path": stage1_reference_path.relative_to(PROJECT_ROOT).as_posix(),
                    "bytes": stage1_reference_path.stat().st_size,
                    "sha256": sha256_file(stage1_reference_path),
                    "identity": stage1_reference_identity,
                },
            },
            "fp32_onnx_artifact": reference_receipt,
            "fp32_capability_audit": reference_audit,
            "fitness_logits_cache": {
                "path": fitness_reference_cache.relative_to(PROJECT_ROOT).as_posix(),
                **fitness_cache_manifest,
            },
            "heldout_probe_sha256": heldout_sha256,
            "heldout_logits_cache": {
                "path": heldout_reference_cache.relative_to(PROJECT_ROOT).as_posix(),
                **heldout_cache_manifest,
            },
            "stage2_fp32": {
                "baseline_report": baseline_report_receipt,
                "metrics": fp32_baseline["metrics"],
            },
            "committed_uniform_int4": {
                "artifact_bytes": uniform4["artifact"]["total_bytes"],
                "kl_divergence": uniform4["metrics"]["kl_divergence"],
            },
        },
        "local_llm": {**proposer_health, "proposal_stats": proposer.stats()},
        "stage1_provider_audit": stage1_provider_audit,
        "search": {
            "generation": search.generation,
            "resume_count": search.resume_count,
            "candidate_count": len(evaluations),
            "islands": config.islands,
            "archive": search.archive.to_dict(),
            "arm_stats": search.arm_stats,
            "heldout_checks": list(search.heldout_checks),
            "checkpoint": {
                "path": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
                "bytes": checkpoint_path.stat().st_size,
                "sha256": sha256_file(checkpoint_path),
            },
        },
        "evaluations": evaluations,
        "stage1_champion": {
            "schedule_fingerprint": search.champion.fingerprint,
            "metrics": asdict(search.champion.metrics),
        },
        "champion": {
            "schedule_fingerprint": final_champion["schedule_fingerprint"],
            "stage1_metrics": final_champion_evaluation["metrics"],
            "stage2_metrics": final_champion["metrics"],
            "full_fitness": final_champion["full_fitness"],
        },
        "uniform_int4_comparison": {
            "baseline_artifact_bytes": uniform4["artifact"]["total_bytes"],
            "baseline_kl_divergence": uniform4["metrics"]["kl_divergence"],
            "baseline_report_sha256": baseline_report_receipt["sha256"],
            "dominating_schedule_fingerprints": sorted(item["schedule_fingerprint"] for item in dominance),
        },
        "stage2_frontier": stage2,
        "stage2_archive": stage2_archive,
        "disk_guardrails": {"before": before_disk, "final": _disk_guardrail()},
    }
    validate_tier1_report(immutable_payload)
    immutable_path = write_content_addressed_json(
        output_path.parent,
        "tier1-immutable",
        immutable_payload,
    )
    report = {
        **immutable_payload,
        "immutable_snapshot": {
            "path": immutable_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(immutable_path),
        },
    }
    validate_tier1_report(report)
    write_json_atomic(output_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SQUEEZE Tier 1 whole-model search")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_tier1(config_path=args.config, resume=args.resume, smoke=args.smoke)
    print(
        json.dumps(
            {
                "output": report["immutable_snapshot"],
                "champion": report["champion"],
                "dominating_schedules": report["uniform_int4_comparison"]["dominating_schedule_fingerprints"],
            },
            sort_keys=True,
        )
    )
    return 0
