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
from squeeze.search.tier1_gguf import (
    GGUFSchedule,
    build_protection_schedules,
    compute_candidate_fitness,
    parse_bench_output,
    parse_perplexity_output,
)
from squeeze.search.tier1_gguf_report import validate_tier1_gguf_report
from squeeze.search.tier1_pipeline import validate_scoped_git_status


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GGUFConfig:
    source_path: Path
    probe_path: Path
    base_logits_path: Path
    candidate_root: Path
    output_path: Path
    baseline_report_path: Path
    lockfile_path: Path
    binary_archive_path: Path
    binary_archive_sha256: str
    source_archive_path: Path
    source_archive_sha256: str
    quantizer_path: Path
    perplexity_path: Path
    bench_path: Path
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
    if payload.get("schema_version") != 1:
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
        output_path=_inside_project(artifacts["output"]),
        baseline_report_path=_inside_project(artifacts["committed_baseline_report"]),
        lockfile_path=_inside_project(artifacts["lockfile"]),
        binary_archive_path=_inside_project(toolchain["binary_archive"]),
        binary_archive_sha256=str(toolchain["binary_archive_sha256"]).lower(),
        source_archive_path=_inside_project(toolchain["source_archive"]),
        source_archive_sha256=str(toolchain["source_archive_sha256"]).lower(),
        quantizer_path=_inside_project(toolchain["quantizer"]),
        perplexity_path=_inside_project(toolchain["perplexity"]),
        bench_path=_inside_project(toolchain["bench"]),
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


def run_monitored(command: Sequence[str]) -> dict[str, Any]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        [str(item) for item in command],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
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
    }
    if process.returncode != 0:
        tail = (stdout + "\n" + stderr)[-4000:]
        raise RuntimeError(f"GGUF command failed ({process.returncode}): {tail}")
    return result


def _build_identity(config: GGUFConfig, receipts: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "config": config.snapshot(),
        "source": receipts["source"],
        "probe": receipts["probe"],
        "base_logits": receipts["base_logits"],
        "binary_archive": receipts["binary_archive"],
        "source_archive": receipts["source_archive"],
        "lockfile": receipts["lockfile"],
        "committed_baseline_report": receipts["baseline_report"],
        "committed_uniform_int4": {
            "artifact_bytes": baseline["artifact"]["total_bytes"],
            "kl_divergence": baseline["metrics"]["kl_divergence"],
        },
    }


def _bench(config: GGUFConfig, model_path: Path) -> dict[str, Any]:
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
        ]
    )
    metrics = parse_bench_output(result["stdout"])
    return {
        **metrics,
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
    uniform4 = next(
        item for item in baseline_report["results"] if item["variant_id"] == "uniform-int4"
    )
    receipts = {
        "source": _receipt(config.source_path),
        "probe": _receipt(config.probe_path),
        "base_logits": _receipt(config.base_logits_path),
        "binary_archive": binary_archive,
        "source_archive": source_archive,
        "lockfile": _receipt(config.lockfile_path),
        "baseline_report": _receipt(config.baseline_report_path),
        "quantizer": _receipt(config.quantizer_path),
        "perplexity": _receipt(config.perplexity_path),
        "bench": _receipt(config.bench_path),
    }
    identity_components = _build_identity(config, receipts, uniform4)
    evaluation_identity = hashlib.sha256(canonical_json_bytes(identity_components)).hexdigest()
    reference_bench = _bench(config, config.source_path)
    print(
        f"GGUF FP16 reference decode={reference_bench['decode_tok_per_s']:.3f} tok/s "
        f"peak_RAM={reference_bench['peak_process_tree_ram_bytes']}",
        flush=True,
    )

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
        dominates = (
            artifact["bytes"] <= uniform4["artifact"]["total_bytes"]
            and perplexity["kl_divergence"] <= uniform4["metrics"]["kl_divergence"]
            and (
                artifact["bytes"] < uniform4["artifact"]["total_bytes"]
                or perplexity["kl_divergence"] < uniform4["metrics"]["kl_divergence"]
            )
        )
        candidates.append(
            {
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
                "dominates_committed_uniform_int4": dominates,
            }
        )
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
        if item["dominates_committed_uniform_int4"]
        and not item["full_fitness"]["hard_rejected"]
    ]
    if not eligible:
        raise RuntimeError(
            "GGUF Tier 1 search found no non-uniform candidate that passes the hard gates "
            "and dominates committed uniform INT4"
        )
    champion = max(
        eligible,
        key=lambda item: (
            item["full_fitness"]["fitness"],
            item["schedule_fingerprint"],
        ),
    )
    final_disk = _disk_snapshot()
    if final_disk["c_free_gib"] < 50 or final_disk["project_gib"] > 100:
        raise RuntimeError(f"GGUF Tier 1 disk guardrail failed: {final_disk}")
    immutable = {
        "schema_version": 1,
        "milestone": "M6-tier1-gguf-rescue-search",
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
        "committed_uniform_int4": {
            "baseline_report": receipts["baseline_report"],
            "artifact_bytes": uniform4["artifact"]["total_bytes"],
            "kl_divergence": uniform4["metrics"]["kl_divergence"],
            "perplexity": uniform4["metrics"]["perplexity"],
        },
        "search": {
            "method": "exhaustive-single-protected-block",
            "base_quant": "Q5_K_M",
            "output_quant": "q8_0",
            "protected_quant": "q8_0",
            "candidate_count": len(candidates),
            "selection_axis": "frozen-full-fitness-after-hard-gates",
        },
        "candidates": candidates,
        "champion": {
            "schedule_fingerprint": champion["schedule_fingerprint"],
            "protected_block": champion["schedule"]["protected_block"],
            "artifact": champion["artifact"],
            "perplexity": champion["perplexity"],
            "runtime": champion["runtime"],
            "full_fitness": champion["full_fitness"],
        },
        "acceptance": {
            "eligible_candidate_fingerprints": sorted(
                item["schedule_fingerprint"] for item in eligible
            ),
            "non_uniform": True,
            "dominates_committed_uniform_int4": True,
            "perplexity_hard_gate_percent": config.max_perplexity_degradation_percent,
            "peak_ram_budget_bytes": config.max_peak_ram_bytes,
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
                "eligible": report["acceptance"]["eligible_candidate_fingerprints"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
