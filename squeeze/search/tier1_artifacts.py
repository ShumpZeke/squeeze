from __future__ import annotations

from collections import Counter
import json
import logging
from pathlib import Path
import shutil
from typing import Any
import uuid

import onnx
from google.protobuf.message import DecodeError
from onnx import helper

from squeeze.baselines.manifest import canonical_json_bytes, content_sha256, write_content_addressed_json
from squeeze.baselines.onnx_artifacts import (
    _quantize_int8,
    artifact_receipt,
    sha256_file,
)
from squeeze.genome import Schedule
from squeeze.search.pipeline import PROJECT_ROOT, _write_canonical_atomic
from squeeze.search.tier1 import INT4_128, INT4_256, INT8, PrecisionSpec


ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "search" / "tier1"


def _attribute(node: onnx.NodeProto, name: str) -> Any:
    matches = [helper.get_attribute_value(attribute) for attribute in node.attribute if attribute.name == name]
    if len(matches) != 1:
        raise ValueError(f"Tier 1 quantized node has no unique {name} attribute: {node.name}")
    return matches[0]


def audit_tier1_graph(
    model: onnx.ModelProto,
    expected: dict[str, PrecisionSpec],
) -> dict[str, Any]:
    if not expected:
        raise ValueError("Tier 1 graph audit requires a nonempty schedule")
    nodes = {node.name: node for node in model.graph.node if node.name}
    failures = []
    for source_name, spec in expected.items():
        source = nodes.get(source_name)
        if source is not None and source.op_type == "MatMul":
            failures.append(f"dense fallback remained for {source_name}")
            continue
        if spec in {INT4_128, INT4_256}:
            replacement = nodes.get(source_name + "_Q4")
            if replacement is None or replacement.op_type != "MatMulNBits":
                failures.append(f"missing MatMulNBits replacement for {source_name}")
                continue
            if int(_attribute(replacement, "bits")) != 4:
                failures.append(f"wrong bit width for {source_name}")
            if int(_attribute(replacement, "block_size")) != spec.block_size:
                failures.append(f"wrong block size for {source_name}")
        elif spec == INT8:
            replacement = nodes.get(source_name + "_quant")
            if replacement is None or replacement.op_type != "MatMulInteger":
                failures.append(f"missing MatMulInteger replacement for {source_name}")
        else:
            failures.append(f"unsupported precision for {source_name}: {spec}")
    if failures:
        raise ValueError("Tier 1 graph has a dense fallback or capability mismatch: " + "; ".join(failures))
    scheduled = Counter(spec.label for spec in expected.values())
    operators = Counter(node.op_type for node in model.graph.node)
    return {
        "accepted": True,
        "dense_fallback_credit": False,
        "expected_runtime": "onnxruntime:CPUExecutionProvider",
        "operator_counts": dict(sorted(operators.items())),
        "scheduled_counts": {
            INT4_128.label: int(scheduled[INT4_128.label]),
            INT4_256.label: int(scheduled[INT4_256.label]),
            "int8": int(scheduled[INT8.label]),
        },
        "scheduled_weight_nodes": {
            name: spec.label for name, spec in sorted(expected.items())
        },
    }


def quantization_passes(
    mapping: dict[str, PrecisionSpec],
) -> tuple[tuple[str, int | None, tuple[str, ...]], ...]:
    passes = []
    for spec in (INT4_128, INT4_256):
        nodes = tuple(sorted(name for name, value in mapping.items() if value == spec))
        if nodes:
            passes.append(("int4", spec.block_size, nodes))
    int8 = tuple(sorted(name for name, value in mapping.items() if value == INT8))
    if int8:
        passes.append(("int8", None, int8))
    covered = {name for _, _, nodes in passes for name in nodes}
    if covered != set(mapping):
        raise ValueError("Tier 1 quantization passes do not cover the schedule")
    return tuple(passes)


def _quantize_int4_block(
    source: Path,
    output: Path,
    *,
    block_size: int,
    excluded_nodes: tuple[str, ...],
) -> None:
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

    quantizer = MatMul4BitsQuantizer(
        str(source),
        block_size=block_size,
        is_symmetric=True,
        accuracy_level=4,
        nodes_to_exclude=list(excluded_nodes),
        op_types_to_quantize=("MatMul",),
        quant_axes=(("MatMul", 0),),
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(output), use_external_data_format=True)


def _remove_artifact(path: Path) -> None:
    for item in path.parent.glob(path.name + "*"):
        item.unlink()


def ensure_tier1_candidate(
    *,
    schedule: Schedule,
    node_specs: dict[str, PrecisionSpec],
    reference_path: Path,
    reference_receipt: dict[str, Any],
) -> dict[str, Any]:
    build_identity = {
        "schema_version": 1,
        "quantizer": {
            "int4": "onnxruntime-MatMul4BitsQuantizer:symmetric:accuracy4",
            "int8": "onnxruntime-dynamic:QInt8:per-channel",
        },
        "reference_artifact": reference_receipt,
        "schedule": schedule.canonical_dict(),
        "schedule_fingerprint": schedule.fingerprint(),
        "node_specs": {name: spec.label for name, spec in sorted(node_specs.items())},
    }
    fingerprint = content_sha256(build_identity)
    candidate_root = ARTIFACT_ROOT / "candidates" / fingerprint
    model_path = candidate_root / "model.onnx"
    cache_manifest = candidate_root / "build-manifest.json"

    def inspect(*, verify_cache: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        model = onnx.load(str(model_path), load_external_data=False)
        audit = audit_tier1_graph(model, node_specs)
        artifact = artifact_receipt(model_path, project_root=PROJECT_ROOT)
        if verify_cache:
            encoded = cache_manifest.read_bytes()
            manifest = json.loads(encoded)
            if encoded != canonical_json_bytes(manifest):
                raise ValueError("Tier 1 candidate cache manifest is not canonical JSON")
            if manifest.get("build_identity") != build_identity:
                raise ValueError("Tier 1 candidate cache identity changed")
            if manifest.get("artifact") != artifact or manifest.get("capability_audit") != audit:
                raise ValueError("Tier 1 candidate cache receipt changed")
        return audit, artifact

    try:
        audit, artifact = inspect(verify_cache=True)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError, DecodeError):
        if candidate_root.exists():
            shutil.rmtree(candidate_root)
        candidate_root.parent.mkdir(parents=True, exist_ok=True)
        staging = candidate_root.parent / f".{fingerprint}.{uuid.uuid4().hex}.building"
        staging.mkdir()
        passes = quantization_passes(node_specs)
        current = reference_path
        root_logger = logging.getLogger()
        previous_level = root_logger.level
        root_logger.setLevel(logging.WARNING)
        try:
            for index, (kind, block_size, included) in enumerate(passes):
                output = staging / ("model.onnx" if index + 1 == len(passes) else f"stage-{index}.onnx")
                if kind == "int4":
                    excluded = tuple(
                        name
                        for name, spec in node_specs.items()
                        if name not in included and spec in {INT4_128, INT4_256, INT8}
                    )
                    _quantize_int4_block(
                        current,
                        output,
                        block_size=int(block_size),
                        excluded_nodes=excluded,
                    )
                else:
                    _quantize_int8(current, output, included_nodes=included)
                if current.parent == staging:
                    _remove_artifact(current)
                current = output
            onnx.checker.check_model(str(staging / "model.onnx"))
            staging.replace(candidate_root)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        finally:
            root_logger.setLevel(previous_level)
        audit, artifact = inspect(verify_cache=False)

    manifest_payload = {
        "schema_version": 1,
        "build_identity": build_identity,
        "artifact": artifact,
        "capability_audit": audit,
    }
    _write_canonical_atomic(cache_manifest, manifest_payload)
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
        "node_specs": {name: spec.label for name, spec in sorted(node_specs.items())},
    }
