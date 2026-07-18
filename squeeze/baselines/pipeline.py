from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from typing import Any, Callable

import psutil
import torch

from squeeze.baselines.manifest import (
    content_sha256,
    validate_baseline_report,
    write_content_addressed_json,
)
from squeeze.baselines.onnx_artifacts import (
    ATTENTION_HEADS,
    HEAD_DIM,
    LAYER_COUNT,
    MODEL_ID,
    MODEL_REVISION,
    artifact_receipt,
    build_quantized_variants,
    ensure_reference_model,
    sha256_file,
)
from squeeze.baselines.runtime import CachedOnnxModel, create_cpu_session, throughput_from_trials
from squeeze.eval.memory import capture_memory_checkpoint, current_process_tree_native_peaks
from squeeze.eval.tier0 import (
    TIER0_MODEL_ID,
    Tier0Protocol,
    _prepare_tier0_assets,
    _prepare_tier0_data_cache,
    evaluate_kl,
    evaluate_perplexity,
    select_cpu_affinity,
    write_json_atomic,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "baselines"
BASELINE_LOCK = PROJECT_ROOT / "requirements" / "baselines-lock.txt"
REQUIRED_VARIANTS = (
    "fp32-reference",
    "uniform-int4",
    "uniform-int8",
    "mixed-edge8-interior4",
)
GIB = 1024**3


@dataclass(frozen=True)
class BaselineProtocol:
    protocol_version: int = 1
    smoke: bool = False
    seed: int = 1729
    provider: str = "CPUExecutionProvider"
    threads: int = 6
    affinity_policy: str = "one-logical-per-physical-core"
    process_priority: str = "high"
    ppl_target_tokens_per_window: int = 512
    ppl_max_windows: int | None = None
    ppl_batch_size: int = 2
    probe_samples: int = 128
    probe_sequence_length: int = 64
    decode_prompt_tokens: int = 64
    decode_new_tokens: int = 512
    decode_warmups: int = 2
    decode_repetitions: int = 3
    decode_aggregation: str = "total-tokens-over-total-seconds"
    cooldown_seconds: float = 30.0
    max_background_cpu_percent: float = 20.0
    background_cpu_attempts: int = 3
    background_cpu_sample_seconds: float = 1.0
    memory_metric: str = "windows-native-peak-private-commit-bytes"

    @classmethod
    def smoke_test(cls) -> "BaselineProtocol":
        return cls(
            smoke=True,
            ppl_target_tokens_per_window=64,
            ppl_max_windows=4,
            ppl_batch_size=2,
            probe_samples=4,
            probe_sequence_length=16,
            decode_prompt_tokens=8,
            decode_new_tokens=8,
            decode_warmups=0,
            decode_repetitions=1,
            cooldown_seconds=0.0,
        )


def validate_request(model_id: str, device: str) -> None:
    if model_id != MODEL_ID or model_id != TIER0_MODEL_ID:
        raise ValueError(f"M4 model must be {MODEL_ID}; received {model_id}")
    if device != "cpu":
        raise ValueError(f"M4 device must be cpu; received {device}")


def resolve_output_path(project_root: Path, output_path: Path) -> Path:
    resolved_root = project_root.resolve()
    resolved_output = (
        output_path.resolve()
        if output_path.is_absolute()
        else (resolved_root / output_path).resolve()
    )
    if resolved_root not in resolved_output.parents:
        raise ValueError(f"Baseline output must stay inside the project: {resolved_output}")
    return resolved_output


def build_provenance(
    *,
    protocol: BaselineProtocol,
    git_commit: str,
    lockfile_sha256: str,
    probe_sha256: str,
) -> dict[str, Any]:
    return {
        "config_snapshot": asdict(protocol),
        "git_commit": git_commit,
        "lockfile_sha256": lockfile_sha256,
        "probe_sha256": probe_sha256,
        "seed": protocol.seed,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    commit = completed.stdout.strip()
    if not commit:
        raise RuntimeError("Git did not return a commit identity")
    return commit


def validate_scoped_git_status(status_output: str) -> None:
    if status_output.strip():
        raise RuntimeError(
            "M4 evidence requires a committed implementation; dirty or untracked runtime scope:\n"
            + status_output.rstrip()
        )


def _require_reproducible_git_state() -> None:
    completed = subprocess.run(
        ["git", "status", "--porcelain", "--", "requirements", "squeeze", "tests"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    validate_scoped_git_status(completed.stdout)


def _tier0_protocol(protocol: BaselineProtocol) -> Tier0Protocol:
    base = Tier0Protocol.smoke_test() if protocol.smoke else Tier0Protocol()
    return replace(
        base,
        seed=protocol.seed,
        torch_threads=protocol.threads,
        ppl_target_tokens_per_window=protocol.ppl_target_tokens_per_window,
        ppl_max_windows=protocol.ppl_max_windows,
        ppl_batch_size=protocol.ppl_batch_size,
        probe_samples=protocol.probe_samples,
        probe_sequence_length=protocol.probe_sequence_length,
    )


def _configure_worker(protocol: BaselineProtocol) -> list[int]:
    os.environ["OMP_NUM_THREADS"] = str(protocol.threads)
    os.environ["MKL_NUM_THREADS"] = str(protocol.threads)
    os.environ["OMP_PROC_BIND"] = "TRUE"
    process = psutil.Process()
    physical = int(psutil.cpu_count(logical=False) or protocol.threads)
    affinity = select_cpu_affinity(process.cpu_affinity(), physical_core_count=physical)
    process.cpu_affinity(affinity)
    if os.name == "nt":
        process.nice(psutil.HIGH_PRIORITY_CLASS)
    return affinity


def _quality_worker(
    sending_connection: Any,
    reference_path: str,
    candidate_path: str,
    ppl_windows: torch.Tensor,
    probe_windows: torch.Tensor,
    protocol: BaselineProtocol,
) -> None:
    try:
        affinity = _configure_worker(protocol)
        started = time.perf_counter()
        reference_session = create_cpu_session(reference_path, threads=protocol.threads)
        if candidate_path == reference_path:
            candidate_session = reference_session
        else:
            candidate_session = create_cpu_session(candidate_path, threads=protocol.threads)
        reference = CachedOnnxModel(
            reference_session,
            layer_count=LAYER_COUNT,
            attention_heads=ATTENTION_HEADS,
            head_dim=HEAD_DIM,
        )
        candidate = CachedOnnxModel(
            candidate_session,
            layer_count=LAYER_COUNT,
            attention_heads=ATTENTION_HEADS,
            head_dim=HEAD_DIM,
        )
        perplexity, ppl_target_tokens = evaluate_perplexity(
            candidate,
            ppl_windows,
            batch_size=protocol.ppl_batch_size,
        )
        kl_divergence = evaluate_kl(
            reference,
            candidate,
            probe_windows,
            batch_size=protocol.ppl_batch_size,
        )
        sending_connection.send(
            {
                "ok": True,
                "payload": {
                    "metrics": {
                        "perplexity": perplexity,
                        "kl_divergence": kl_divergence,
                    },
                    "details": {
                        "cpu_affinity": affinity,
                        "elapsed_seconds": time.perf_counter() - started,
                        "ppl_target_tokens": ppl_target_tokens,
                    },
                },
            }
        )
    except BaseException:
        sending_connection.send({"ok": False, "error": traceback.format_exc()})
    finally:
        sending_connection.close()


def _wait_for_clean_cpu(protocol: BaselineProtocol) -> list[float]:
    readings = []
    for _ in range(protocol.background_cpu_attempts):
        reading = float(psutil.cpu_percent(interval=protocol.background_cpu_sample_seconds))
        readings.append(reading)
        if reading <= protocol.max_background_cpu_percent:
            return readings
    raise RuntimeError(
        f"Background CPU remained above {protocol.max_background_cpu_percent}%: {readings}"
    )


def _performance_worker(
    sending_connection: Any,
    candidate_path: str,
    prompt: torch.Tensor,
    protocol: BaselineProtocol,
) -> None:
    try:
        affinity = _configure_worker(protocol)
        if protocol.cooldown_seconds:
            time.sleep(protocol.cooldown_seconds)
        background = _wait_for_clean_cpu(protocol)
        started = time.perf_counter()
        checkpoints = {"before_session_load": capture_memory_checkpoint()}
        session = create_cpu_session(candidate_path, threads=protocol.threads)
        if session.get_providers() != [protocol.provider]:
            raise RuntimeError(f"Unexpected ONNX providers: {session.get_providers()}")
        model = CachedOnnxModel(
            session,
            layer_count=LAYER_COUNT,
            attention_heads=ATTENTION_HEADS,
            head_dim=HEAD_DIM,
        )
        checkpoints["after_session_load"] = capture_memory_checkpoint()
        attention_mask = torch.ones_like(prompt)

        def generate_once() -> torch.Tensor:
            output = model.generate(
                input_ids=prompt,
                attention_mask=attention_mask,
                max_new_tokens=protocol.decode_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            if output.shape[1] - prompt.shape[1] != protocol.decode_new_tokens:
                raise RuntimeError("ONNX decode stopped before the fixed token count")
            return output

        for _ in range(protocol.decode_warmups):
            generate_once()
        trial_seconds = []
        for _ in range(protocol.decode_repetitions):
            trial_started = time.perf_counter()
            generate_once()
            elapsed = time.perf_counter() - trial_started
            if elapsed <= 0:
                raise RuntimeError("ONNX decode benchmark clock did not advance")
            trial_seconds.append(elapsed)
        tok_per_s = throughput_from_trials(
            new_tokens=protocol.decode_new_tokens,
            elapsed_seconds=trial_seconds,
        )
        checkpoints["after_decode"] = capture_memory_checkpoint()
        peak_working_set, peak_private = current_process_tree_native_peaks()
        sending_connection.send(
            {
                "ok": True,
                "payload": {
                    "metrics": {
                        "tok_per_s": tok_per_s,
                        "peak_ram_bytes": int(peak_private),
                    },
                    "details": {
                        "background_cpu_samples_percent": background,
                        "cpu_affinity": affinity,
                        "decode_trial_seconds": trial_seconds,
                        "elapsed_seconds": time.perf_counter() - started,
                        "memory_checkpoints": checkpoints,
                        "peak_private_bytes": int(peak_private),
                        "peak_working_set_bytes": int(peak_working_set),
                    },
                },
            }
        )
    except BaseException:
        sending_connection.send({"ok": False, "error": traceback.format_exc()})
    finally:
        sending_connection.close()


def _run_worker(
    target: Callable[..., None],
    args: tuple[Any, ...],
    *,
    timeout_seconds: float,
) -> dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    receiving, sending = context.Pipe(duplex=False)
    process = context.Process(target=target, args=(sending, *args))
    process.start()
    sending.close()
    try:
        if not receiving.poll(timeout_seconds):
            process.terminate()
            process.join(30)
            raise TimeoutError(f"Baseline worker exceeded {timeout_seconds} seconds")
        message = receiving.recv()
    finally:
        receiving.close()
    process.join(30)
    if process.is_alive():
        process.terminate()
        process.join(30)
        raise RuntimeError("Baseline worker did not exit after returning a result")
    if process.exitcode != 0 or message.get("ok") is not True:
        raise RuntimeError("Baseline worker failed:\n" + message.get("error", "no traceback"))
    return message["payload"]


def _measure_variant(
    *,
    reference_path: Path,
    candidate_path: Path,
    ppl_windows: torch.Tensor,
    probe_windows: torch.Tensor,
    protocol: BaselineProtocol,
) -> tuple[dict[str, float | int], dict[str, Any]]:
    quality = _run_worker(
        _quality_worker,
        (
            str(reference_path),
            str(candidate_path),
            ppl_windows,
            probe_windows,
            protocol,
        ),
        timeout_seconds=1800.0,
    )
    prompt = probe_windows[:1, : protocol.decode_prompt_tokens].contiguous()
    performance = _run_worker(
        _performance_worker,
        (str(candidate_path), prompt, protocol),
        timeout_seconds=1200.0,
    )
    metrics = {**quality["metrics"], **performance["metrics"]}
    if any(not math.isfinite(float(value)) for value in metrics.values()):
        raise ValueError("Baseline worker returned a non-finite metric")
    return metrics, {"quality": quality["details"], "performance": performance["details"]}


def _comparison(metrics: dict[str, Any], artifact_bytes: int, reference: dict[str, Any]) -> dict[str, float]:
    reference_metrics = reference["metrics"]
    return {
        "artifact_compression_ratio": reference["artifact"]["total_bytes"] / artifact_bytes,
        "kl_divergence": float(metrics["kl_divergence"]),
        "peak_ram_ratio": reference_metrics["peak_ram_bytes"] / metrics["peak_ram_bytes"],
        "perplexity_degradation_percent": (
            (metrics["perplexity"] - reference_metrics["perplexity"])
            / reference_metrics["perplexity"]
            * 100.0
        ),
        "speedup": metrics["tok_per_s"] / reference_metrics["tok_per_s"],
    }


def _ranking(results: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [result for result in results if result["variant_id"] != "fp32-reference"]
    ordered = sorted(
        candidates,
        key=lambda result: (
            result["comparison_to_reference"]["perplexity_degradation_percent"],
            result["metrics"]["kl_divergence"],
            -result["metrics"]["tok_per_s"],
            result["artifact"]["total_bytes"],
            result["metrics"]["peak_ram_bytes"],
        ),
    )
    return {
        "ordered_variants": [result["variant_id"] for result in ordered],
        "policy": (
            "Lexicographic measured axes: lower perplexity degradation, lower KL, higher CPU tok/s, "
            "fewer artifact bytes, then lower peak private commit. No nominal bit width or dense fallback receives credit."
        ),
    }


def run_baselines(
    *,
    model_id: str,
    device: str,
    output_path: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    validate_request(model_id, device)
    output_path = resolve_output_path(PROJECT_ROOT, output_path)
    protocol = BaselineProtocol.smoke_test() if smoke else BaselineProtocol()
    before_disk = _disk_guardrail()
    _require_reproducible_git_state()
    if not BASELINE_LOCK.is_file():
        raise FileNotFoundError(f"Resolved baseline lockfile is missing: {BASELINE_LOCK}")

    tier0_protocol = _tier0_protocol(protocol)
    data_cache = _prepare_tier0_data_cache(tier0_protocol)
    assets = _prepare_tier0_assets(tier0_protocol, data_cache_path=data_cache)
    reference_path = ARTIFACT_ROOT / "fp32-reference" / "model.onnx"
    reference_audit = ensure_reference_model(
        snapshot_path=assets.snapshot_path,
        model_path=reference_path,
        threads=protocol.threads,
    )
    quantized = build_quantized_variants(reference_path, ARTIFACT_ROOT)
    after_artifacts_disk = _disk_guardrail()

    variant_data: dict[str, dict[str, Any]] = {
        "fp32-reference": {
            "model_path": reference_path,
            "schedule": {name: "fp32" for name in reference_audit["scheduled_weight_nodes"]},
            "capability_audit": reference_audit,
        },
        **quantized,
    }
    provenance = build_provenance(
        protocol=protocol,
        git_commit=_git_commit(),
        lockfile_sha256=sha256_file(BASELINE_LOCK),
        probe_sha256=assets.probe_sha256,
    )

    results: list[dict[str, Any]] = []
    manifest_directory = ARTIFACT_ROOT / "manifests"
    for variant_id in REQUIRED_VARIANTS:
        entry = variant_data[variant_id]
        artifact = artifact_receipt(entry["model_path"], project_root=PROJECT_ROOT)
        manifest_payload = {
            "schema_version": 1,
            "variant_id": variant_id,
            "source": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "model_fingerprint": assets.model_fingerprint,
            },
            "provenance": provenance,
            "schedule": entry["schedule"],
            "capability_audit": entry["capability_audit"],
            "artifact": artifact,
        }
        manifest_path = write_content_addressed_json(
            manifest_directory,
            f"{variant_id}-manifest",
            manifest_payload,
        )
        print(f"Measuring {variant_id} with isolated quality/performance workers...", flush=True)
        metrics, details = _measure_variant(
            reference_path=reference_path,
            candidate_path=entry["model_path"],
            ppl_windows=assets.ppl_windows,
            probe_windows=assets.probe_windows,
            protocol=protocol,
        )
        result = {
            "variant_id": variant_id,
            "artifact": artifact,
            "artifact_manifest": {
                "path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
                "sha256": content_sha256(manifest_payload),
            },
            "capability_audit": entry["capability_audit"],
            "metrics": metrics,
            "details": details,
        }
        results.append(result)
        print(
            f"{variant_id}: bytes={artifact['total_bytes']}, ppl={metrics['perplexity']:.6f}, "
            f"KL={metrics['kl_divergence']:.8f}, tok/s={metrics['tok_per_s']:.4f}, "
            f"peak={metrics['peak_ram_bytes']}",
            flush=True,
        )
        gc.collect()

    reference_result = results[0]
    for result in results:
        result["comparison_to_reference"] = _comparison(
            result["metrics"],
            result["artifact"]["total_bytes"],
            reference_result,
        )
    immutable_payload = {
        "schema_version": 1,
        "milestone": "M4-permanent-manual-baselines",
        "created_at_utc": _utc_now(),
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "fingerprint": assets.model_fingerprint,
        },
        "dataset": {
            "id": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
            "fingerprint": assets.wikitext_sha256,
        },
        "provenance": provenance,
        "results": results,
        "ranking": _ranking(results),
        "disk_guardrails": {
            "before": before_disk,
            "after_artifacts": after_artifacts_disk,
            "final": _disk_guardrail(),
        },
    }
    validate_baseline_report(immutable_payload)
    immutable_path = write_content_addressed_json(
        output_path.parent,
        "baselines-immutable",
        immutable_payload,
    )
    report = {
        **immutable_payload,
        "immutable_snapshot": {
            "path": immutable_path.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": content_sha256(immutable_payload),
        },
    }
    validate_baseline_report(report)
    write_json_atomic(output_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and measure permanent SQUEEZE M4 baselines")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "baselines.json")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_baselines(
        model_id=args.model,
        device=args.device,
        output_path=args.output,
        smoke=args.smoke,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "immutable_snapshot": report["immutable_snapshot"],
                "ranking": report["ranking"]["ordered_variants"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
