from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import tomllib
from typing import Any, Sequence

import psutil

from squeeze.baselines.manifest import (
    canonical_json_bytes,
    validate_baseline_report,
    write_content_addressed_json,
)
from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.eval.tier0 import write_json_atomic
from squeeze.eval.tier0 import select_cpu_affinity
from squeeze.search.tier1_gguf import (
    GGUFSchedule,
    build_protection_schedules,
    compute_candidate_fitness,
    parse_bench_output,
    parse_perplexity_output,
)
from squeeze.search.tier1_gguf_report import validate_tier1_gguf_report
from squeeze.search.tier1_pipeline import validate_scoped_git_status
from squeeze.search.tier1_structure_report import verify_tier1_structure_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GGUFConfig:
    source_path: Path
    probe_path: Path
    base_logits_path: Path
    candidate_root: Path
    uniform_root: Path
    joint_root: Path
    joint_output_path: Path
    imatrix_path: Path
    output_path: Path
    baseline_report_path: Path
    structural_report_path: Path
    lockfile_path: Path
    binary_archive_path: Path
    binary_archive_sha256: str
    source_archive_path: Path
    source_archive_sha256: str
    quantizer_path: Path
    perplexity_path: Path
    bench_path: Path
    imatrix_tool_path: Path
    model_id: str
    model_revision: str
    block_count: int
    release: str
    release_commit: str
    seed: int
    threads: int
    context_tokens: int
    chunks: int
    decode_prompt_tokens: int
    decode_new_tokens: int
    decode_repetitions: int
    benchmark_cooldown_seconds: float
    max_background_cpu_percent: float
    clean_cpu_samples: int
    clean_cpu_interval_seconds: float
    clean_cpu_wait_timeout_seconds: float
    max_perplexity_degradation_percent: float
    max_peak_ram_bytes: int
    replay_relative_tolerance: float

    def snapshot(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in tuple(payload.items()):
            if isinstance(value, Path):
                payload[key] = _relative(value)
        return payload


def _inside_project(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as error:
        raise ValueError(f"GGUF path must stay inside the project: {resolved}") from error
    return resolved


def _relative(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def load_gguf_config(path: Path) -> GGUFConfig:
    config_path = _inside_project(path)
    payload = tomllib.loads(config_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2:
        raise ValueError("GGUF Tier 1 config schema version is invalid")
    model = payload["model"]
    artifacts = payload["artifacts"]
    toolchain = payload["toolchain"]
    measurement = payload["measurement"]
    gate = payload["gate"]
    config = GGUFConfig(
        source_path=_inside_project(artifacts["source_fp16"]),
        probe_path=_inside_project(artifacts["probe_text"]),
        base_logits_path=_inside_project(artifacts["base_logits"]),
        candidate_root=_inside_project(artifacts["candidate_root"]),
        uniform_root=_inside_project(artifacts["uniform_root"]),
        joint_root=_inside_project(artifacts["joint_root"]),
        joint_output_path=_inside_project(artifacts["joint_output"]),
        imatrix_path=_inside_project(artifacts["imatrix"]),
        output_path=_inside_project(artifacts["output"]),
        baseline_report_path=_inside_project(artifacts["committed_baseline_report"]),
        structural_report_path=_inside_project(artifacts["structural_search_report"]),
        lockfile_path=_inside_project(artifacts["lockfile"]),
        binary_archive_path=_inside_project(toolchain["binary_archive"]),
        binary_archive_sha256=str(toolchain["binary_archive_sha256"]).lower(),
        source_archive_path=_inside_project(toolchain["source_archive"]),
        source_archive_sha256=str(toolchain["source_archive_sha256"]).lower(),
        quantizer_path=_inside_project(toolchain["quantizer"]),
        perplexity_path=_inside_project(toolchain["perplexity"]),
        bench_path=_inside_project(toolchain["bench"]),
        imatrix_tool_path=_inside_project(toolchain["imatrix"]),
        model_id=str(model["id"]),
        model_revision=str(model["revision"]),
        block_count=int(model["block_count"]),
        release=str(toolchain["release"]),
        release_commit=str(toolchain["commit"]),
        seed=int(payload["seed"]),
        threads=int(measurement["threads"]),
        context_tokens=int(measurement["context_tokens"]),
        chunks=int(measurement["chunks"]),
        decode_prompt_tokens=int(measurement["decode_prompt_tokens"]),
        decode_new_tokens=int(measurement["decode_new_tokens"]),
        decode_repetitions=int(measurement["decode_repetitions"]),
        benchmark_cooldown_seconds=float(measurement["benchmark_cooldown_seconds"]),
        max_background_cpu_percent=float(measurement["max_background_cpu_percent"]),
        clean_cpu_samples=int(measurement["clean_cpu_samples"]),
        clean_cpu_interval_seconds=float(measurement["clean_cpu_interval_seconds"]),
        clean_cpu_wait_timeout_seconds=float(
            measurement["clean_cpu_wait_timeout_seconds"]
        ),
        max_perplexity_degradation_percent=float(
            gate["max_perplexity_degradation_percent"]
        ),
        max_peak_ram_bytes=int(gate["max_peak_ram_bytes"]),
        replay_relative_tolerance=float(gate["metric_replay_relative_tolerance"]),
    )
    if config.block_count <= 0 or config.threads <= 0 or config.chunks <= 0:
        raise ValueError("GGUF search dimensions and thread count must be positive")
    if config.max_perplexity_degradation_percent != 10.0:
        raise ValueError("GGUF Tier 1 must preserve the frozen 10% perplexity hard gate")
    if not 0 < config.replay_relative_tolerance <= 0.02:
        raise ValueError("GGUF replay tolerance must be in (0, 0.02]")
    if not 0 <= config.max_background_cpu_percent <= 100:
        raise ValueError("GGUF clean-load CPU threshold must be in [0, 100]")
    if config.clean_cpu_samples <= 0:
        raise ValueError("GGUF clean-load sample count must be positive")
    if config.clean_cpu_interval_seconds <= 0:
        raise ValueError("GGUF clean-load sample interval must be positive")
    if config.benchmark_cooldown_seconds < 30.0:
        raise ValueError("GGUF benchmark cooldown must be at least 30 seconds")
    if config.clean_cpu_wait_timeout_seconds < (
        config.clean_cpu_samples * config.clean_cpu_interval_seconds
    ):
        raise ValueError("GGUF clean-load timeout cannot be shorter than its sample window")
    return config


def _receipt(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"GGUF evidence artifact is missing or empty: {path}")
    return {
        "path": _relative(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _require_sha(path: Path, expected: str, label: str) -> dict[str, Any]:
    receipt = _receipt(path)
    if receipt["sha256"] != expected:
        raise ValueError(
            f"{label} hash mismatch: expected {expected}, received {receipt['sha256']}"
        )
    return receipt


def _require_reproducible_git_state() -> None:
    completed = subprocess.run(
        [
            "git",
            "status",
            "--porcelain",
            "--",
            "requirements",
            "configs",
            "squeeze",
            "tests",
        ],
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


def _process_tree_rss(pid: int) -> int:
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total


def run_monitored(
    command: Sequence[str],
    *,
    cpu_threads: int | None = None,
) -> dict[str, Any]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    environment = os.environ.copy()
    if cpu_threads is not None:
        environment.update(
            {
                "OMP_NUM_THREADS": str(cpu_threads),
                "MKL_NUM_THREADS": str(cpu_threads),
                "OMP_PROC_BIND": "TRUE",
                "KMP_AFFINITY": "granularity=fine,compact,1,0",
            }
        )
    process = subprocess.Popen(
        [str(item) for item in command],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
        env=environment,
    )
    cpu_affinity: list[int] | None = None
    priority_class = "default"
    if cpu_threads is not None:
        child = psutil.Process(process.pid)
        physical = int(psutil.cpu_count(logical=False) or cpu_threads)
        cpu_affinity = select_cpu_affinity(
            child.cpu_affinity(),
            physical_core_count=min(physical, cpu_threads),
        )
        child.cpu_affinity(cpu_affinity)
        if os.name == "nt":
            child.nice(psutil.HIGH_PRIORITY_CLASS)
            priority_class = "high"
    stop = threading.Event()
    peak_ram = 0

    def monitor() -> None:
        nonlocal peak_ram
        while not stop.wait(0.01):
            peak_ram = max(peak_ram, _process_tree_rss(process.pid))

    thread = threading.Thread(target=monitor, name="gguf-process-tree-ram", daemon=True)
    started = time.perf_counter()
    thread.start()
    stdout, stderr = process.communicate()
    elapsed = time.perf_counter() - started
    peak_ram = max(peak_ram, _process_tree_rss(process.pid))
    stop.set()
    thread.join(timeout=2.0)
    result = {
        "command": [str(item) for item in command],
        "returncode": process.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "elapsed_seconds": elapsed,
        "peak_process_tree_ram_bytes": peak_ram,
        "cpu_affinity": cpu_affinity,
        "priority_class": priority_class,
    }
    if process.returncode != 0:
        tail = (stdout + "\n" + stderr)[-4000:]
        raise RuntimeError(f"GGUF command failed ({process.returncode}): {tail}")
    return result


def _build_identity(
    config: GGUFConfig,
    receipts: dict[str, Any],
    historical_baseline: dict[str, Any],
    same_runtime_uniform4: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "config": config.snapshot(),
        "source": receipts["source"],
        "probe": receipts["probe"],
        "base_logits": receipts["base_logits"],
        "binary_archive": receipts["binary_archive"],
        "source_archive": receipts["source_archive"],
        "lockfile": receipts["lockfile"],
        "committed_baseline_report": receipts["baseline_report"],
        "structural_search_report": receipts["structural_report"],
        "historical_cross_runtime_uniform_int4": {
            "artifact_bytes": historical_baseline["artifact"]["total_bytes"],
            "kl_divergence": historical_baseline["metrics"]["kl_divergence"],
        },
        "same_runtime_uniform4": [
            {
                "variant_id": item["variant_id"],
                "artifact": item["artifact"],
                "perplexity": item["perplexity"],
                "runtime": item["runtime"],
            }
            for item in same_runtime_uniform4
        ],
    }


def wait_for_clean_cpu(
    *,
    max_percent: float,
    samples_required: int,
    interval_seconds: float,
    timeout_seconds: float,
    sample_cpu: Any | None = None,
    clock: Any | None = None,
) -> dict[str, Any]:
    """Wait for a consecutive clean CPU window, or refuse the measurement."""

    sample_cpu = psutil.cpu_percent if sample_cpu is None else sample_cpu
    clock = time.monotonic if clock is None else clock
    started = clock()
    observations: list[float] = []
    consecutive = 0
    while True:
        value = float(sample_cpu(interval=interval_seconds))
        if not math.isfinite(value) or value < 0 or value > 100:
            raise RuntimeError(f"GGUF clean-load sampler returned invalid CPU usage: {value}")
        observations.append(value)
        consecutive = consecutive + 1 if value <= max_percent else 0
        if consecutive >= samples_required:
            accepted_window = observations[-samples_required:]
            return {
                "accepted": True,
                "max_background_cpu_percent": max_percent,
                "samples_required": samples_required,
                "sample_interval_seconds": interval_seconds,
                "wait_timeout_seconds": timeout_seconds,
                "observed_samples_percent": observations,
                "accepted_window_percent": accepted_window,
                "waited_seconds": clock() - started,
            }
        if clock() - started >= timeout_seconds:
            raise RuntimeError(
                "GGUF Stage-2 measurement refused: background CPU load stayed dirty "
                f"(threshold={max_percent}%, observations={observations})"
            )


def _bench(config: GGUFConfig, model_path: Path) -> dict[str, Any]:
    time.sleep(config.benchmark_cooldown_seconds)
    load_guard = wait_for_clean_cpu(
        max_percent=config.max_background_cpu_percent,
        samples_required=config.clean_cpu_samples,
        interval_seconds=config.clean_cpu_interval_seconds,
        timeout_seconds=config.clean_cpu_wait_timeout_seconds,
    )
    load_guard["cooldown_seconds"] = config.benchmark_cooldown_seconds
    result = run_monitored(
        [
            str(config.bench_path),
            "-m",
            str(model_path),
            "-t",
            str(config.threads),
            "-p",
            str(config.decode_prompt_tokens),
            "-n",
            str(config.decode_new_tokens),
            "-r",
            str(config.decode_repetitions),
            "-o",
            "json",
        ],
        cpu_threads=config.threads,
    )
    metrics = parse_bench_output(result["stdout"])
    return {
        **metrics,
        "load_guard": load_guard,
        "cpu_affinity": result["cpu_affinity"],
        "priority_class": result["priority_class"],
        "peak_process_tree_ram_bytes": result["peak_process_tree_ram_bytes"],
        "elapsed_seconds": result["elapsed_seconds"],
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
    }


def _quantize(config: GGUFConfig, schedule: GGUFSchedule, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    args = schedule.quantize_arguments()
    command = [
        str(config.quantizer_path),
        *args[:-1],
        str(config.source_path),
        str(temporary),
        args[-1],
        str(config.threads),
    ]
    try:
        result = run_monitored(command)
        combined = result["stdout"] + "\n" + result["stderr"]
        marker = f"blk.{schedule.protected_block}."
        override_lines = [
            line for line in combined.splitlines() if "applying manual override" in line
        ]
        if len(override_lines) != 4 or any(marker not in line for line in override_lines):
            raise RuntimeError("llama-quantize did not apply exactly four protected-block overrides")
        if f"{schedule.output_quant})" not in combined and f"to {schedule.output_quant}" not in combined:
            raise RuntimeError("llama-quantize did not record the requested output tensor type")
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError("llama-quantize did not create a model artifact")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "manual_override_count": len(override_lines),
        "protected_block_marker": marker,
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
        "elapsed_seconds": result["elapsed_seconds"],
    }


def _quantize_uniform(
    config: GGUFConfig,
    quant_type: str,
    destination: Path,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    command = [
        str(config.quantizer_path),
        str(config.source_path),
        str(temporary),
        quant_type,
        str(config.threads),
    ]
    try:
        result = run_monitored(command)
        combined = result["stdout"] + "\n" + result["stderr"]
        if "applying manual override" in combined:
            raise RuntimeError("uniform GGUF baseline unexpectedly applied a tensor override")
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError("uniform GGUF quantization did not create a model artifact")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "quant_type": quant_type,
        "manual_override_count": 0,
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
        "elapsed_seconds": result["elapsed_seconds"],
    }


def _perplexity(config: GGUFConfig, model_path: Path) -> dict[str, Any]:
    result = run_monitored(
        [
            str(config.perplexity_path),
            "-m",
            str(model_path),
            "-f",
            str(config.probe_path),
            "-t",
            str(config.threads),
            "-c",
            str(config.context_tokens),
            "-b",
            str(config.context_tokens),
            "-ub",
            str(config.context_tokens),
            "--chunks",
            str(config.chunks),
            "--kl-divergence",
            "--kl-divergence-base",
            str(config.base_logits_path),
        ]
    )
    combined = result["stdout"] + "\n" + result["stderr"]
    return {
        **parse_perplexity_output(combined),
        "peak_process_tree_ram_bytes": result["peak_process_tree_ram_bytes"],
        "elapsed_seconds": result["elapsed_seconds"],
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
    }


def _disk_snapshot() -> dict[str, float]:
    usage = psutil.disk_usage(str(PROJECT_ROOT.anchor))
    project_bytes = sum(
        path.stat().st_size
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file()
    )
    return {
        "c_free_gib": usage.free / (1024**3),
        "project_gib": project_bytes / (1024**3),
    }


def _measure_uniform4(
    config: GGUFConfig,
    *,
    quant_type: str,
) -> dict[str, Any]:
    model_path = config.uniform_root / quant_type.lower() / "model.gguf"
    print(f"GGUF same-runtime comparator: {quant_type}", flush=True)
    quantization = _quantize_uniform(config, quant_type, model_path)
    artifact = _receipt(model_path)
    perplexity = _perplexity(config, model_path)
    bench = _bench(config, model_path)
    peak_ram = max(
        int(perplexity["peak_process_tree_ram_bytes"]),
        int(bench["peak_process_tree_ram_bytes"]),
    )
    runtime_valid = (
        bench["decode_tok_per_s"] > 0
        and perplexity["perplexity"] > 0
        and peak_ram <= config.max_peak_ram_bytes
    )
    measured = {
        "variant_id": quant_type,
        "artifact": artifact,
        "quantization": quantization,
        "perplexity": perplexity,
        "runtime": {
            "accepted": runtime_valid,
            "engine": "llama.cpp",
            "release": config.release,
            "decode": bench,
            "peak_process_tree_ram_bytes": peak_ram,
        },
    }
    print(
        f"  bytes={artifact['bytes']} KL={perplexity['kl_divergence']:.6f} "
        f"dPPL={perplexity['perplexity_degradation_percent']:.3f}% "
        f"decode={bench['decode_tok_per_s']:.3f} tok/s",
        flush=True,
    )
    return measured


def _dominates(candidate: dict[str, Any], comparator: dict[str, Any]) -> bool:
    candidate_bytes = int(candidate["artifact"]["bytes"])
    candidate_kl = float(candidate["perplexity"]["kl_divergence"])
    comparator_bytes = int(comparator["artifact"]["bytes"])
    comparator_kl = float(comparator["perplexity"]["kl_divergence"])
    return (
        candidate_bytes <= comparator_bytes
        and candidate_kl <= comparator_kl
        and (candidate_bytes < comparator_bytes or candidate_kl < comparator_kl)
    )


def run_tier1_gguf(*, config_path: Path) -> dict[str, Any]:
    config = load_gguf_config(config_path)
    _require_reproducible_git_state()
    before_disk = _disk_snapshot()
    for required in (
        config.source_path,
        config.probe_path,
        config.base_logits_path,
        config.lockfile_path,
        config.baseline_report_path,
        config.structural_report_path,
        config.quantizer_path,
        config.perplexity_path,
        config.bench_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"GGUF Tier 1 prerequisite is missing: {required}")

    binary_archive = _require_sha(
        config.binary_archive_path,
        config.binary_archive_sha256,
        "llama.cpp binary archive",
    )
    source_archive = _require_sha(
        config.source_archive_path,
        config.source_archive_sha256,
        "llama.cpp source archive",
    )
    baseline_report = json.loads(config.baseline_report_path.read_text(encoding="utf-8"))
    validate_baseline_report(baseline_report)
    historical_uniform4 = next(
        item for item in baseline_report["results"] if item["variant_id"] == "uniform-int4"
    )
    verify_tier1_structure_report(config.structural_report_path)
    receipts = {
        "source": _receipt(config.source_path),
        "probe": _receipt(config.probe_path),
        "base_logits": _receipt(config.base_logits_path),
        "binary_archive": binary_archive,
        "source_archive": source_archive,
        "lockfile": _receipt(config.lockfile_path),
        "baseline_report": _receipt(config.baseline_report_path),
        "structural_report": _receipt(config.structural_report_path),
        "quantizer": _receipt(config.quantizer_path),
        "perplexity": _receipt(config.perplexity_path),
        "bench": _receipt(config.bench_path),
    }
    reference_bench = _bench(config, config.source_path)
    print(
        f"GGUF FP16 reference decode={reference_bench['decode_tok_per_s']:.3f} tok/s "
        f"peak_RAM={reference_bench['peak_process_tree_ram_bytes']}",
        flush=True,
    )
    same_runtime_uniform4 = [
        _measure_uniform4(config, quant_type=quant_type)
        for quant_type in ("Q4_0", "Q4_K_M")
    ]
    identity_components = _build_identity(
        config,
        receipts,
        historical_uniform4,
        same_runtime_uniform4,
    )
    evaluation_identity = hashlib.sha256(canonical_json_bytes(identity_components)).hexdigest()

    candidates: list[dict[str, Any]] = []
    for index, schedule in enumerate(build_protection_schedules(block_count=config.block_count), 1):
        fingerprint = schedule.fingerprint()
        model_path = config.candidate_root / fingerprint / "model.gguf"
        print(
            f"GGUF candidate {index}/{config.block_count}: protect block "
            f"{schedule.protected_block} ({fingerprint[:12]})",
            flush=True,
        )
        quantization = _quantize(config, schedule, model_path)
        artifact = _receipt(model_path)
        perplexity = _perplexity(config, model_path)
        bench = _bench(config, model_path)
        peak_ram = max(
            int(perplexity["peak_process_tree_ram_bytes"]),
            int(bench["peak_process_tree_ram_bytes"]),
        )
        runtime_valid = (
            quantization["manual_override_count"] == 4
            and bench["decode_tok_per_s"] > 0
            and perplexity["perplexity"] > 0
        )
        fitness = compute_candidate_fitness(
            source_bytes=receipts["source"]["bytes"],
            artifact_bytes=artifact["bytes"],
            candidate_tok_per_s=bench["decode_tok_per_s"],
            reference_tok_per_s=reference_bench["decode_tok_per_s"],
            kl_divergence=perplexity["kl_divergence"],
            candidate_perplexity=perplexity["perplexity"],
            reference_perplexity=perplexity["reference_perplexity"],
            peak_ram_bytes=peak_ram,
            max_peak_ram_bytes=config.max_peak_ram_bytes,
            runtime_valid=runtime_valid,
        )
        if perplexity["perplexity_degradation_percent"] > config.max_perplexity_degradation_percent:
            if "perplexity-degradation-over-10-percent" not in fitness["rejection_reasons"]:
                raise RuntimeError("GGUF hard-gate threshold drifted from the frozen fitness")
        candidate = {
                "schedule": schedule.canonical_dict(),
                "schedule_fingerprint": fingerprint,
                "artifact": artifact,
                "quantization": quantization,
                "perplexity": perplexity,
                "runtime": {
                    "accepted": runtime_valid,
                    "engine": "llama.cpp",
                    "release": config.release,
                    "decode": bench,
                    "peak_process_tree_ram_bytes": peak_ram,
                },
                "full_fitness": fitness,
            }
        candidate["dominates_same_runtime_uniform4"] = sorted(
            comparator["variant_id"]
            for comparator in same_runtime_uniform4
            if _dominates(candidate, comparator)
        )
        candidates.append(candidate)
        print(
            f"  bytes={artifact['bytes']} KL={perplexity['kl_divergence']:.6f} "
            f"dPPL={perplexity['perplexity_degradation_percent']:.3f}% "
            f"decode={bench['decode_tok_per_s']:.3f} tok/s "
            f"hard_reject={fitness['hard_rejected']}",
            flush=True,
        )

    eligible = [
        item
        for item in candidates
        if item["dominates_same_runtime_uniform4"]
        and not item["full_fitness"]["hard_rejected"]
    ]
    champion = (
        max(
            eligible,
            key=lambda item: (
                item["full_fitness"]["fitness"],
                item["schedule_fingerprint"],
            ),
        )
        if eligible
        else None
    )
    status = "accepted" if champion is not None else "gate-failed"
    final_disk = _disk_snapshot()
    if final_disk["c_free_gib"] < 50 or final_disk["project_gib"] > 100:
        raise RuntimeError(f"GGUF Tier 1 disk guardrail failed: {final_disk}")
    immutable = {
        "schema_version": 2,
        "milestone": "M6-tier1-gguf-rescue-search",
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "id": config.model_id,
            "revision": config.model_revision,
            "block_count": config.block_count,
            "target_runtime": "llama.cpp-cpu",
        },
        "provenance": {
            "config_snapshot": config.snapshot(),
            "evaluation_identity": evaluation_identity,
            "evaluation_identity_components": identity_components,
            "git_commit": _git_commit(),
            "seed": config.seed,
        },
        "toolchain": {
            "release": config.release,
            "commit": config.release_commit,
            "receipts": {
                key: receipts[key]
                for key in (
                    "binary_archive",
                    "source_archive",
                    "quantizer",
                    "perplexity",
                    "bench",
                )
            },
        },
        "reference": {
            "source_fp16": receipts["source"],
            "probe": receipts["probe"],
            "base_logits": receipts["base_logits"],
            "fp16_decode": reference_bench,
        },
        "same_runtime_uniform4": {
            "protocol": "identical-llama.cpp-toolchain-probe-logits-and-runtime",
            "comparators": same_runtime_uniform4,
        },
        "historical_cross_runtime_uniform_int4": {
            "baseline_report": receipts["baseline_report"],
            "artifact_bytes": historical_uniform4["artifact"]["total_bytes"],
            "kl_divergence": historical_uniform4["metrics"]["kl_divergence"],
            "perplexity": historical_uniform4["metrics"]["perplexity"],
            "excluded_from_acceptance": True,
            "reason": "different runtime and probe identity; retained only as historical context",
        },
        "search": {
            "method": "exhaustive-single-protected-block",
            "base_quant": "Q5_K_M",
            "output_quant": "q8_0",
            "protected_quant": "q8_0",
            "candidate_count": len(candidates),
            "selection_axis": "frozen-full-fitness-after-hard-gates",
            "structural_evidence": receipts["structural_report"],
        },
        "candidates": candidates,
        "champion": (
            {
                "schedule_fingerprint": champion["schedule_fingerprint"],
                "protected_block": champion["schedule"]["protected_block"],
                "artifact": champion["artifact"],
                "perplexity": champion["perplexity"],
                "runtime": champion["runtime"],
                "full_fitness": champion["full_fitness"],
            }
            if champion is not None
            else None
        ),
        "acceptance": {
            "eligible_candidate_fingerprints": sorted(
                item["schedule_fingerprint"] for item in eligible
            ),
            "non_uniform": champion is not None,
            "dominates_same_runtime_uniform4": champion is not None,
            "perplexity_hard_gate_percent": config.max_perplexity_degradation_percent,
            "peak_ram_budget_bytes": config.max_peak_ram_bytes,
            "failure_reason": (
                None
                if champion is not None
                else "no hard-gate-valid candidate Pareto-dominated a same-runtime uniform-4 comparator"
            ),
        },
        "disk_guardrails": {"before": before_disk, "final": final_disk},
    }
    validate_tier1_gguf_report(immutable)
    immutable_path = write_content_addressed_json(
        config.output_path.parent,
        "tier1-gguf-immutable",
        immutable,
    )
    report = {
        **immutable,
        "immutable_snapshot": _receipt(immutable_path),
    }
    validate_tier1_gguf_report(report)
    write_json_atomic(config.output_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SQUEEZE Tier 1 GGUF rescue search")
    parser.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_tier1_gguf(config_path=args.config)
    print(
        json.dumps(
            {
                "output": report["immutable_snapshot"],
                "champion": report["champion"],
                "status": report["status"],
                "eligible": report["acceptance"]["eligible_candidate_fingerprints"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
