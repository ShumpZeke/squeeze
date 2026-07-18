from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from squeeze.baselines.manifest import canonical_json_bytes, write_content_addressed_json
from squeeze.baselines.onnx_artifacts import sha256_file
from squeeze.eval.tier0 import write_json_atomic
from squeeze.search.gguf_prune import _load_gguf, write_pruned_fp16_gguf
from squeeze.search.tier1_gguf import compute_candidate_fitness, GGUFSchedule
from squeeze.search.tier1_gguf_pipeline import (
    GGUFConfig,
    PROJECT_ROOT,
    _bench,
    _disk_snapshot,
    _git_commit,
    _perplexity,
    _quantize,
    _quantize_uniform,
    _receipt,
    _require_reproducible_git_state,
    _require_sha,
    load_gguf_config,
    run_monitored,
)
from squeeze.search.tier1_joint import build_joint_schedules, GGUFJointSchedule
from squeeze.search.tier1_joint_report import validate_tier1_joint_report


JOINT_DECODE_REPETITIONS = 100
JOINT_STABILITY_ATTEMPTS = 3
SAME_RUNTIME_ANCHORS = ("FP16", "Q8_0", "Q4_0", "Q4_K_M")
EVOPRESS_REPOSITORY_URL = "https://github.com/IST-DASLab/EvoPress"
EVOPRESS_PAPER_URL = "https://arxiv.org/abs/2410.14649"


def _temporary_gguf(destination: Path, label: str) -> Path:
    return destination.parent / f".{destination.stem}.{label}.{os.getpid()}.tmp.gguf"


def _measurement_identity(components: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(components)).hexdigest()


def _load_measurement_cache(
    path: Path,
    *,
    identity_components: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    expected = _measurement_identity(identity_components)
    measurement = payload.get("measurement")
    if (
        payload.get("schema_version") != 1
        or payload.get("identity_components") != identity_components
        or payload.get("identity") != expected
        or not isinstance(measurement, dict)
        or payload.get("measurement_sha256")
        != hashlib.sha256(canonical_json_bytes(measurement)).hexdigest()
    ):
        return None
    return measurement


def _write_measurement_cache(
    path: Path,
    *,
    identity_components: dict[str, Any],
    measurement: dict[str, Any],
) -> None:
    write_json_atomic(
        path,
        {
            "schema_version": 1,
            "identity_components": identity_components,
            "identity": _measurement_identity(identity_components),
            "measurement_sha256": hashlib.sha256(
                canonical_json_bytes(measurement)
            ).hexdigest(),
            "measurement": measurement,
        },
    )


def _artifact_matches(receipt: object) -> bool:
    if not isinstance(receipt, dict):
        return False
    try:
        path = (PROJECT_ROOT / receipt["path"]).resolve()
        path.relative_to(PROJECT_ROOT)
        return (
            path.is_file()
            and path.stat().st_size == receipt["bytes"]
            and sha256_file(path) == receipt["sha256"]
        )
    except (KeyError, OSError, TypeError, ValueError):
        return False


def _resolve_measurement_commit(requested: str | None) -> str:
    current = _git_commit()
    if requested is None:
        return current
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", f"{requested}^{{commit}}"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    resolved = completed.stdout.strip()
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", resolved, current],
        cwd=PROJECT_ROOT,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ValueError("measurement resume commit must be an ancestor of HEAD")
    return resolved


def _generate_imatrix(config: GGUFConfig, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_gguf(destination, "imatrix")
    temporary.unlink(missing_ok=True)
    command = [
        str(config.imatrix_tool_path),
        "-m",
        str(config.source_path),
        "-f",
        str(config.probe_path),
        "-o",
        str(temporary),
        "--output-format",
        "gguf",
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
        "--process-output",
        "--no-ppl",
    ]
    try:
        result = run_monitored(command, cpu_threads=config.threads)
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError("llama-imatrix did not create an importance matrix")
        reader = _load_gguf().GGUFReader(temporary)
        general_type = reader.get_field("general.type")
        chunk_count = reader.get_field("imatrix.chunk_count")
        chunk_size = reader.get_field("imatrix.chunk_size")
        names = {tensor.name for tensor in reader.tensors}
        valid_metadata = (
            general_type is not None
            and general_type.contents() == "imatrix"
            and chunk_count is not None
            and int(chunk_count.contents()) == config.chunks
            and chunk_size is not None
            and int(chunk_size.contents()) == config.context_tokens
            and "output.weight.in_sum2" in names
            and "output.weight.counts" in names
        )
        entry_count = len(reader.tensors) // 2
        del reader, general_type, chunk_count, chunk_size, names
        gc.collect()
        if (
            not valid_metadata
        ):
            raise RuntimeError("llama-imatrix output metadata does not match the fixed protocol")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "chunks": config.chunks,
        "context_tokens": config.context_tokens,
        "process_output": True,
        "output_format": "gguf",
        "entry_count": entry_count,
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
        "elapsed_seconds": result["elapsed_seconds"],
    }


def _quantize_imatrix(
    config: GGUFConfig,
    *,
    source: Path,
    imatrix: Path,
    destination: Path,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_gguf(destination, "dynamic")
    temporary.unlink(missing_ok=True)
    command = [
        str(config.quantizer_path),
        "--imatrix",
        str(imatrix),
        str(source),
        str(temporary),
        "Q4_K_M",
        str(config.threads),
    ]
    try:
        result = run_monitored(command)
        combined = result["stdout"] + "\n" + result["stderr"]
        if "importance matrix" not in combined.lower():
            raise RuntimeError("llama-quantize did not report using the importance matrix")
        if "applying manual override" in combined:
            raise RuntimeError("dynamic Q4_K_M unexpectedly applied a tensor override")
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError("dynamic Q4_K_M quantization did not create an artifact")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "quant_type": "Q4_K_M",
        "imatrix_sha256": sha256_file(imatrix),
        "manual_override_count": 0,
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
        "elapsed_seconds": result["elapsed_seconds"],
    }


def _quantize_joint(
    config: GGUFConfig,
    *,
    schedule: GGUFJointSchedule,
    source: Path,
    destination: Path,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_gguf(destination, "joint")
    temporary.unlink(missing_ok=True)
    arguments = schedule.quantize_arguments()
    command = [
        str(config.quantizer_path),
        *arguments[:-1],
        str(source),
        str(temporary),
        arguments[-1],
        str(config.threads),
    ]
    try:
        result = run_monitored(command)
        combined = result["stdout"] + "\n" + result["stderr"]
        marker = f"blk.{schedule.remapped_protected_block}."
        override_lines = [
            line for line in combined.splitlines() if "applying manual override" in line
        ]
        if len(override_lines) != 4 or any(marker not in line for line in override_lines):
            raise RuntimeError(
                "llama-quantize did not apply exactly four remapped protected-block overrides"
            )
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError("joint GGUF quantization did not create an artifact")
        reader = _load_gguf().GGUFReader(temporary)
        output_tensor = next(
            (tensor for tensor in reader.tensors if tensor.name == "output.weight"),
            None,
        )
        protected_tensors = [
            tensor
            for tensor in reader.tensors
            if tensor.name.startswith(marker)
            and tensor.name.endswith(".weight")
            and getattr(tensor.tensor_type, "name", "").lower()
            == schedule.protected_quant.lower()
        ]
        types_valid = (
            output_tensor is not None
            and getattr(output_tensor.tensor_type, "name", "").lower()
            == schedule.output_quant.lower()
            and len(protected_tensors) == 4
        )
        del reader, output_tensor, protected_tensors
        gc.collect()
        if not types_valid:
            raise RuntimeError("joint GGUF tensor types do not match the requested schedule")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "base_quant": schedule.base_quant,
        "output_quant": schedule.output_quant,
        "protected_quant": schedule.protected_quant,
        "manual_override_count": len(override_lines),
        "protected_block_marker": marker,
        "stdout_sha256": hashlib.sha256(result["stdout"].encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result["stderr"].encode("utf-8")).hexdigest(),
        "elapsed_seconds": result["elapsed_seconds"],
    }


def _runtime(
    config: GGUFConfig,
    *,
    perplexity: dict[str, Any],
    decode: dict[str, Any],
    quantization_valid: bool,
) -> dict[str, Any]:
    peak_ram = max(
        int(perplexity["peak_process_tree_ram_bytes"]),
        int(decode["peak_process_tree_ram_bytes"]),
    )
    accepted = (
        quantization_valid
        and perplexity["perplexity"] > 0
        and decode["decode_tok_per_s"] > 0
        and peak_ram <= config.max_peak_ram_bytes
    )
    return {
        "accepted": accepted,
        "engine": "llama.cpp",
        "release": config.release,
        "decode": decode,
        "peak_process_tree_ram_bytes": peak_ram,
    }


def _joint_bench(config: GGUFConfig, model_path: Path) -> dict[str, Any]:
    sessions: list[dict[str, Any]] = []
    steady_config = replace(config, decode_repetitions=JOINT_DECODE_REPETITIONS)
    for _ in range(JOINT_STABILITY_ATTEMPTS):
        measured = {
            **_bench(steady_config, model_path),
            "decode_repetitions": JOINT_DECODE_REPETITIONS,
        }
        sessions.append(measured)
    pairs = [
        (
            abs(sessions[left]["decode_tok_per_s"] - sessions[right]["decode_tok_per_s"])
            / max(
                abs(sessions[left]["decode_tok_per_s"]),
                abs(sessions[right]["decode_tok_per_s"]),
            ),
            left,
            right,
        )
        for left in range(len(sessions))
        for right in range(left + 1, len(sessions))
    ]
    relative_spread, left_index, right_index = min(pairs)
    if relative_spread <= config.replay_relative_tolerance:
        left = sessions[left_index]["decode_tok_per_s"]
        right = sessions[right_index]["decode_tok_per_s"]
        return {
            **sessions[right_index],
            "decode_tok_per_s": (left + right) / 2.0,
            "stability_runs": sessions,
            "selected_pair_indices": [left_index, right_index],
            "selected_pair_relative_spread": relative_spread,
            "stability_relative_tolerance": config.replay_relative_tolerance,
            "measurement_attempts": len(sessions),
            "stability_selection_rule": "minimum-relative-spread-among-three",
        }
    speeds = [item["decode_tok_per_s"] for item in sessions]
    raise RuntimeError(
        "joint steady-state decode did not produce a stable pair "
        f"within {config.replay_relative_tolerance:.2%}: {speeds}"
    )


def _measure_anchor(
    config: GGUFConfig,
    *,
    variant_id: str,
    identity_dependencies: dict[str, Any],
) -> dict[str, Any]:
    if variant_id not in SAME_RUNTIME_ANCHORS:
        raise ValueError(f"unsupported same-runtime anchor: {variant_id}")
    model_path = (
        config.source_path
        if variant_id == "FP16"
        else config.joint_root / "anchors" / variant_id.lower() / "model.gguf"
    )
    cache_path = config.joint_root / "cache" / "anchors" / f"{variant_id.lower()}.json"
    identity = {
        **identity_dependencies,
        "kind": "same-runtime-anchor",
        "variant_id": variant_id,
    }
    measured = _load_measurement_cache(cache_path, identity_components=identity)
    if measured is not None and _artifact_matches(measured.get("artifact")):
        print(f"Tier 1 joint anchor {variant_id}: resumed measurement cache", flush=True)
        return measured

    print(f"Tier 1 joint anchor {variant_id}: measuring fixed evaluator", flush=True)
    if variant_id == "FP16":
        quantization = {
            "quant_type": "F16",
            "manual_override_count": 0,
            "source_reused": True,
        }
    else:
        quantization = _quantize_uniform(config, variant_id, model_path)
    artifact = _receipt(model_path)
    perplexity = _perplexity(config, model_path)
    decode = _joint_bench(config, model_path)
    runtime = _runtime(
        config,
        perplexity=perplexity,
        decode=decode,
        quantization_valid=True,
    )
    measured = {
        "variant_id": variant_id,
        "artifact": artifact,
        "quantization": quantization,
        "perplexity": perplexity,
        "runtime": runtime,
    }
    _write_measurement_cache(
        cache_path,
        identity_components=identity,
        measurement=measured,
    )
    return measured


def _select_per_layer_dynamic_baseline(per_layer: dict[str, Any]) -> dict[str, Any]:
    eligible = [
        candidate
        for candidate in per_layer["candidates"]
        if candidate["full_fitness"]["hard_rejected"] is False
    ]
    if not eligible:
        raise ValueError("per-layer report has no hard-gate-valid dynamic-baseline candidate")
    return max(
        eligible,
        key=lambda candidate: (
            candidate["full_fitness"]["fitness"],
            candidate["schedule_fingerprint"],
        ),
    )


def _dominates(candidate: dict[str, Any], comparator: dict[str, Any]) -> bool:
    candidate_bytes = candidate["artifact"]["bytes"]
    candidate_kl = candidate["perplexity"]["kl_divergence"]
    comparator_bytes = comparator["artifact"]["bytes"]
    comparator_kl = comparator["perplexity"]["kl_divergence"]
    return (
        candidate_bytes <= comparator_bytes
        and candidate_kl <= comparator_kl
        and (candidate_bytes < comparator_bytes or candidate_kl < comparator_kl)
    )


def _matches_dynamic(candidate: dict[str, Any], dynamic: dict[str, Any]) -> bool:
    candidate_bytes = candidate["artifact"]["bytes"]
    candidate_kl = candidate["perplexity"]["kl_divergence"]
    candidate_speed = candidate["runtime"]["decode"]["decode_tok_per_s"]
    dynamic_bytes = dynamic["artifact"]["bytes"]
    dynamic_kl = dynamic["perplexity"]["kl_divergence"]
    dynamic_speed = dynamic["runtime"]["decode"]["decode_tok_per_s"]
    return (
        candidate_bytes <= dynamic_bytes
        and candidate_kl <= dynamic_kl
        and candidate_speed >= dynamic_speed
        and (
            candidate_bytes < dynamic_bytes
            or candidate_kl < dynamic_kl
            or candidate_speed > dynamic_speed
        )
    )


def _load_per_layer_report(config: GGUFConfig, config_path: Path) -> dict[str, Any]:
    from squeeze.verify.tier1_gguf import verify_tier1_gguf

    result = verify_tier1_gguf(
        config.output_path,
        config_path=config_path,
        replay=False,
    )
    if result.get("evidence_valid") is not True:
        raise ValueError("joint search requires valid fair per-layer GGUF evidence")
    report = json.loads(config.output_path.read_text(encoding="utf-8"))
    if report["reference"]["source_fp16"] != _receipt(config.source_path):
        raise ValueError("per-layer report source does not match the joint source")
    if report["reference"]["probe"] != _receipt(config.probe_path):
        raise ValueError("per-layer report probe does not match the joint probe")
    if report["reference"]["base_logits"] != _receipt(config.base_logits_path):
        raise ValueError("per-layer report logits do not match the joint logits")
    return report


def run_tier1_joint(
    *,
    config_path: Path,
    resume_measurement_commit: str | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_gguf_config(config_path)
    _require_reproducible_git_state()
    if config.block_count != 12 or config.context_tokens != 512 or config.chunks != 16:
        raise ValueError("joint kill test requires the frozen 12-block/512-token/16-chunk protocol")
    before_disk = _disk_snapshot()
    if before_disk["c_free_gib"] < 50 or before_disk["project_gib"] > 100:
        raise RuntimeError(f"Tier 1 joint pre-run disk guardrail failed: {before_disk}")
    for required in (
        config.source_path,
        config.probe_path,
        config.base_logits_path,
        config.lockfile_path,
        config.structural_report_path,
        config.output_path,
        config.quantizer_path,
        config.perplexity_path,
        config.bench_path,
        config.imatrix_tool_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Tier 1 joint prerequisite is missing: {required}")

    per_layer = _load_per_layer_report(config, config_path)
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
    receipts = {
        "source": _receipt(config.source_path),
        "probe": _receipt(config.probe_path),
        "base_logits": _receipt(config.base_logits_path),
        "lockfile": _receipt(config.lockfile_path),
        "per_layer_report": _receipt(config.output_path),
        "structural_report": _receipt(config.structural_report_path),
        "binary_archive": binary_archive,
        "source_archive": source_archive,
        "quantizer": _receipt(config.quantizer_path),
        "perplexity": _receipt(config.perplexity_path),
        "bench": _receipt(config.bench_path),
        "imatrix": _receipt(config.imatrix_tool_path),
    }
    measurement_commit = _resolve_measurement_commit(resume_measurement_commit)
    measurement_dependencies = {
        "git_commit": measurement_commit,
        "config": config.snapshot(),
        "source_fp16": receipts["source"],
        "probe": receipts["probe"],
        "base_logits": receipts["base_logits"],
        "per_layer_report": receipts["per_layer_report"],
        "structural_search_report": receipts["structural_report"],
        "toolchain": {
            name: receipts[name]
            for name in ("quantizer", "perplexity", "bench", "imatrix")
        },
        "joint_decode_repetitions": JOINT_DECODE_REPETITIONS,
        "joint_stability_attempts": JOINT_STABILITY_ATTEMPTS,
    }

    anchors = [
        _measure_anchor(
            config,
            variant_id=variant_id,
            identity_dependencies=measurement_dependencies,
        )
        for variant_id in SAME_RUNTIME_ANCHORS
    ]
    anchor_by_id = {anchor["variant_id"]: anchor for anchor in anchors}
    comparators = [anchor_by_id["Q4_0"], anchor_by_id["Q4_K_M"]]
    reference_decode = anchor_by_id["FP16"]["runtime"]["decode"]
    reference_perplexity = anchor_by_id["FP16"]["perplexity"]

    calibrated_path = config.joint_root / "calibrated" / "q4_k_m-imatrix.gguf"
    calibrated_cache_path = config.joint_root / "cache" / "calibrated.json"
    calibrated_identity = {
        **measurement_dependencies,
        "kind": "calibrated-imatrix-Q4_K_M",
    }
    calibrated = _load_measurement_cache(
        calibrated_cache_path,
        identity_components=calibrated_identity,
    )
    if (
        calibrated is None
        or not _artifact_matches(calibrated.get("imatrix"))
        or not _artifact_matches(calibrated.get("artifact"))
    ):
        print("Tier 1 joint: generating the fixed-probe importance matrix", flush=True)
        imatrix_generation = _generate_imatrix(config, config.imatrix_path)
        imatrix_receipt = _receipt(config.imatrix_path)
        print("Tier 1 joint: measuring imatrix-calibrated Q4_K_M", flush=True)
        calibrated_quant = _quantize_imatrix(
            config,
            source=config.source_path,
            imatrix=config.imatrix_path,
            destination=calibrated_path,
        )
        calibrated_artifact = _receipt(calibrated_path)
        calibrated_perplexity = _perplexity(config, calibrated_path)
        calibrated_decode = _joint_bench(config, calibrated_path)
        calibrated_runtime = _runtime(
            config,
            perplexity=calibrated_perplexity,
            decode=calibrated_decode,
            quantization_valid=True,
        )
        calibrated = {
            "method": "llama.cpp-imatrix-calibrated-Q4_K_M",
            "calibration_protocol": {
                "probe_sha256": receipts["probe"]["sha256"],
                "chunks": config.chunks,
                "context_tokens": config.context_tokens,
                "process_output": True,
                "generation": imatrix_generation,
            },
            "imatrix": imatrix_receipt,
            "artifact": calibrated_artifact,
            "quantization": calibrated_quant,
            "perplexity": calibrated_perplexity,
            "runtime": calibrated_runtime,
        }
        _write_measurement_cache(
            calibrated_cache_path,
            identity_components=calibrated_identity,
            measurement=calibrated,
        )
    else:
        print("Tier 1 joint: resuming cached calibrated measurement", flush=True)
    calibrated_artifact = calibrated["artifact"]
    calibrated_perplexity = calibrated["perplexity"]
    calibrated_decode = calibrated["runtime"]["decode"]
    print(
        f"  bytes={calibrated_artifact['bytes']} "
        f"KL={calibrated_perplexity['kl_divergence']:.6f} "
        f"dPPL={calibrated_perplexity['perplexity_degradation_percent']:.3f}% "
        f"decode={calibrated_decode['decode_tok_per_s']:.3f} tok/s",
        flush=True,
    )

    selected_per_layer = _select_per_layer_dynamic_baseline(per_layer)
    dynamic_schedule = GGUFSchedule(**selected_per_layer["schedule"])
    dynamic_identity = {
        **measurement_dependencies,
        "kind": "evopress-style-exhaustive-per-layer-GGUF",
        "source_schedule_fingerprint": selected_per_layer["schedule_fingerprint"],
        "source_artifact": selected_per_layer["artifact"],
    }
    dynamic_cache_path = config.joint_root / "cache" / "dynamic-per-layer.json"
    dynamic = _load_measurement_cache(
        dynamic_cache_path,
        identity_components=dynamic_identity,
    )
    if dynamic is None or not _artifact_matches(dynamic.get("artifact")):
        dynamic_path = (PROJECT_ROOT / selected_per_layer["artifact"]["path"]).resolve()
        print(
            "Tier 1 joint: measuring exhaustive non-uniform per-layer baseline",
            flush=True,
        )
        dynamic_perplexity = _perplexity(config, dynamic_path)
        dynamic_decode = _joint_bench(config, dynamic_path)
        dynamic_runtime = _runtime(
            config,
            perplexity=dynamic_perplexity,
            decode=dynamic_decode,
            quantization_valid=True,
        )
        remaining_budget_gib = 100.0 - before_disk["project_gib"]
        dynamic = {
            "method": "evopress-style-exhaustive-per-layer-GGUF",
            "equivalence_scope": (
                "model-level non-uniform allocation proxy; not the EvoPress implementation"
            ),
            "selection_rationale": (
                "exhaustive evaluation of all 12 protected-block allocations selects the "
                "exact optimum inside the smallest deployable Tier-1 non-uniform GGUF family"
            ),
            "selection_protocol": {
                "candidate_count": len(per_layer["candidates"]),
                "hard_gate_valid_count": sum(
                    candidate["full_fitness"]["hard_rejected"] is False
                    for candidate in per_layer["candidates"]
                ),
                "objective": "maximum-frozen-full-fitness-then-fingerprint",
                "source_schedule_fingerprint": selected_per_layer[
                    "schedule_fingerprint"
                ],
                "source_schedule": dynamic_schedule.canonical_dict(),
            },
            "evopress_feasibility": {
                "official_repository": EVOPRESS_REPOSITORY_URL,
                "official_paper": EVOPRESS_PAPER_URL,
                "official_calibration_tokens": 8_000_000,
                "official_database_storage_gb_range": [100, 200],
                "official_database_min_gib": 100_000_000_000 / (1024**3),
                "remaining_project_budget_gib": remaining_budget_gib,
                "direct_reproduction_excluded": True,
                "reason": (
                    "the official 100-200 GB quantization database exceeds the "
                    "remaining frozen 100 GiB project budget"
                ),
            },
            "artifact": selected_per_layer["artifact"],
            "quantization": selected_per_layer["quantization"],
            "perplexity": dynamic_perplexity,
            "runtime": dynamic_runtime,
        }
        _write_measurement_cache(
            dynamic_cache_path,
            identity_components=dynamic_identity,
            measurement=dynamic,
        )
    else:
        print("Tier 1 joint: resuming cached dynamic per-layer measurement", flush=True)
    print(
        f"  bytes={dynamic['artifact']['bytes']} "
        f"KL={dynamic['perplexity']['kl_divergence']:.6f} "
        f"dPPL={dynamic['perplexity']['perplexity_degradation_percent']:.3f}% "
        f"decode={dynamic['runtime']['decode']['decode_tok_per_s']:.3f} tok/s",
        flush=True,
    )

    candidates: list[dict[str, Any]] = []
    transient_root = config.joint_root / "transient"
    transient_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="joint-pruned-", dir=transient_root) as directory:
        directory_path = Path(directory)
        for index, schedule in enumerate(
            build_joint_schedules(block_count=config.block_count), 1
        ):
            fingerprint = schedule.fingerprint()
            pruned_path = directory_path / f"drop-{schedule.dropped_block}.gguf"
            model_path = config.joint_root / "candidates" / fingerprint / "model.gguf"
            print(
                f"Tier 1 joint candidate {index}/{config.block_count}: drop block "
                f"{schedule.dropped_block}, protect original block {schedule.protected_block} "
                f"as remapped block {schedule.remapped_protected_block}",
                flush=True,
            )
            candidate_identity = {
                **measurement_dependencies,
                "kind": "physical-drop-plus-protected-precision",
                "schedule": schedule.canonical_dict(),
            }
            candidate_cache_path = (
                config.joint_root / "cache" / "candidates" / f"{fingerprint}.json"
            )
            candidate = _load_measurement_cache(
                candidate_cache_path,
                identity_components=candidate_identity,
            )
            if candidate is None or not _artifact_matches(candidate.get("artifact")):
                prune_receipt = write_pruned_fp16_gguf(
                    config.source_path,
                    pruned_path,
                    dropped_block=schedule.dropped_block,
                )
                prune_transform = {
                    key: value for key, value in prune_receipt.items() if key != "path"
                }
                quantization = _quantize_joint(
                    config,
                    schedule=schedule,
                    source=pruned_path,
                    destination=model_path,
                )
                artifact = _receipt(model_path)
                perplexity = _perplexity(config, model_path)
                decode = _joint_bench(config, model_path)
                runtime = _runtime(
                    config,
                    perplexity=perplexity,
                    decode=decode,
                    quantization_valid=quantization["manual_override_count"] == 4,
                )
                fitness = compute_candidate_fitness(
                    source_bytes=receipts["source"]["bytes"],
                    artifact_bytes=artifact["bytes"],
                    candidate_tok_per_s=decode["decode_tok_per_s"],
                    reference_tok_per_s=reference_decode["decode_tok_per_s"],
                    kl_divergence=perplexity["kl_divergence"],
                    candidate_perplexity=perplexity["perplexity"],
                    reference_perplexity=perplexity["reference_perplexity"],
                    peak_ram_bytes=runtime["peak_process_tree_ram_bytes"],
                    max_peak_ram_bytes=config.max_peak_ram_bytes,
                    runtime_valid=runtime["accepted"],
                )
                candidate = {
                    "schedule": schedule.canonical_dict(),
                    "schedule_fingerprint": fingerprint,
                    "artifact": artifact,
                    "prune_transform": prune_transform,
                    "quantization": quantization,
                    "perplexity": perplexity,
                    "runtime": runtime,
                    "full_fitness": fitness,
                }
                _write_measurement_cache(
                    candidate_cache_path,
                    identity_components=candidate_identity,
                    measurement=candidate,
                )
            else:
                artifact = candidate["artifact"]
                perplexity = candidate["perplexity"]
                decode = candidate["runtime"]["decode"]
                fitness = candidate["full_fitness"]
                print("  resumed content-addressed measurement cache", flush=True)
            candidate["dominates_same_runtime_uniform4"] = sorted(
                comparator["variant_id"]
                for comparator in comparators
                if _dominates(candidate, comparator)
            )
            candidate["matches_or_beats_dynamic_baseline"] = _matches_dynamic(
                candidate, dynamic
            )
            candidate["matches_or_beats_calibrated_baseline"] = _matches_dynamic(
                candidate, calibrated
            )
            candidates.append(candidate)
            pruned_path.unlink(missing_ok=True)
            print(
                f"  bytes={artifact['bytes']} KL={perplexity['kl_divergence']:.6f} "
                f"dPPL={perplexity['perplexity_degradation_percent']:.3f}% "
                f"decode={decode['decode_tok_per_s']:.3f} tok/s "
                f"hard_reject={fitness['hard_rejected']}",
                flush=True,
            )

    eligible = [
        item
        for item in candidates
        if item["dominates_same_runtime_uniform4"]
        and not item["full_fitness"]["hard_rejected"]
    ]
    research_eligible = [
        item for item in eligible if item["matches_or_beats_dynamic_baseline"]
    ]
    calibrated_eligible = [
        item for item in eligible if item["matches_or_beats_calibrated_baseline"]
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
        raise RuntimeError(f"Tier 1 joint disk guardrail failed: {final_disk}")

    tool_receipts = {
        name: receipts[name]
        for name in (
            "binary_archive",
            "source_archive",
            "quantizer",
            "perplexity",
            "bench",
            "imatrix",
        )
    }
    identity_components = {
        "config": config.snapshot(),
        "measurement_git_commit": measurement_commit,
        "source_fp16": receipts["source"],
        "probe": receipts["probe"],
        "base_logits": receipts["base_logits"],
        "per_layer_report": receipts["per_layer_report"],
        "structural_search_report": receipts["structural_report"],
        "toolchain_receipts": tool_receipts,
        "same_runtime_anchors": anchors,
        "same_runtime_uniform4": comparators,
        "calibrated_baseline": calibrated,
        "dynamic_baseline": dynamic,
    }
    immutable = {
        "schema_version": 2,
        "milestone": "M6-tier1-joint-kill-test",
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "id": config.model_id,
            "revision": config.model_revision,
            "source_block_count": config.block_count,
            "candidate_block_count": config.block_count - 1,
            "target_runtime": "llama.cpp-cpu",
        },
        "provenance": {
            "config_snapshot": config.snapshot(),
            "evaluation_identity_components": identity_components,
            "evaluation_identity": hashlib.sha256(
                canonical_json_bytes(identity_components)
            ).hexdigest(),
            "git_commit": _git_commit(),
            "measurement_git_commit": measurement_commit,
            "seed": config.seed,
        },
        "toolchain": {
            "release": config.release,
            "commit": config.release_commit,
            "receipts": tool_receipts,
        },
        "reference": {
            "source_fp16": receipts["source"],
            "probe": receipts["probe"],
            "base_logits": receipts["base_logits"],
            "per_layer_report": receipts["per_layer_report"],
            "structural_search_report": receipts["structural_report"],
            "fp16_decode": reference_decode,
            "fp16_perplexity": reference_perplexity,
        },
        "same_runtime_anchors": anchors,
        "same_runtime_uniform4": comparators,
        "calibrated_baseline": calibrated,
        "dynamic_baseline": dynamic,
        "search": {
            "method": "exhaustive-physical-drop-plus-protected-precision",
            "candidate_count": len(candidates),
            "source_block_count": config.block_count,
            "candidate_block_count": config.block_count - 1,
            "drop_choices": list(range(config.block_count)),
        },
        "candidates": candidates,
        "champion": champion,
        "acceptance": {
            "eligible_candidate_fingerprints": sorted(
                item["schedule_fingerprint"] for item in eligible
            ),
            "research_value_candidate_fingerprints": sorted(
                item["schedule_fingerprint"] for item in research_eligible
            ),
            "perplexity_hard_gate_percent": config.max_perplexity_degradation_percent,
            "peak_ram_budget_bytes": config.max_peak_ram_bytes,
            "uniform_frontier_status": "passed" if eligible else "failed",
            "dynamic_baseline_status": (
                "passed" if research_eligible else "failed"
            ),
            "calibrated_baseline_status": (
                "passed" if calibrated_eligible else "failed"
            ),
            "highest_risk_assumption_status": (
                "supported" if research_eligible else "failed"
            ),
            "failure_reason": (
                None
                if eligible
                else "no hard-gate-valid joint candidate dominated a same-runtime uniform-4 comparator"
            ),
        },
        "disk_guardrails": {"before": before_disk, "final": final_disk},
    }
    validate_tier1_joint_report(immutable)
    immutable_path = write_content_addressed_json(
        config.joint_output_path.parent,
        "tier1-joint-immutable",
        immutable,
    )
    report = {**immutable, "immutable_snapshot": _receipt(immutable_path)}
    validate_tier1_joint_report(report)
    write_json_atomic(config.joint_output_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the SQUEEZE Tier 1 joint kill test")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--resume-measurement-commit",
        help="reuse complete identity-bound measurement caches from an ancestor commit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_tier1_joint(
        config_path=args.config,
        resume_measurement_commit=args.resume_measurement_commit,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "champion": (
                    report["champion"]["schedule_fingerprint"]
                    if report["champion"] is not None
                    else None
                ),
                "uniform_frontier": report["acceptance"]["uniform_frontier_status"],
                "dynamic_baseline": report["acceptance"]["dynamic_baseline_status"],
                "immutable_snapshot": report["immutable_snapshot"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
