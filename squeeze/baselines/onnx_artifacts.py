from __future__ import annotations

from collections.abc import Iterable
import gc
import hashlib
import logging
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import onnx
import torch
from transformers.cache_utils import DynamicCache

from squeeze.baselines.graph import (
    audit_quantized_graph,
    audit_reference_graph,
    classify_mixed_schedule,
    discover_weight_matmuls,
    uniform_schedule,
)
from squeeze.baselines.runtime import create_cpu_session


MODEL_ID = "EleutherAI/pythia-160m"
MODEL_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"
LAYER_COUNT = 12
ATTENTION_HEADS = 12
HEAD_DIM = 64


class CachedLogitsExport(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.layer_count = int(inner.config.num_hidden_layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *past: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        cache = DynamicCache(
            [(past[2 * index], past[2 * index + 1]) for index in range(self.layer_count)],
            config=self.inner.config,
        )
        result = self.inner(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        flat_cache: list[torch.Tensor] = []
        for layer in result.past_key_values.layers:
            flat_cache.extend((layer.keys, layer.values))
        return (result.logits, *flat_cache)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _external_locations(model_path: Path) -> set[str]:
    model = onnx.load(str(model_path), load_external_data=False)
    locations: set[str] = set()
    for initializer in model.graph.initializer:
        if initializer.data_location != onnx.TensorProto.EXTERNAL:
            continue
        entries = {item.key: item.value for item in initializer.external_data}
        location = entries.get("location")
        if not location:
            raise ValueError(f"External initializer has no location: {initializer.name}")
        locations.add(location)
    return locations


def artifact_receipt(model_path: Path, *, project_root: Path) -> dict[str, Any]:
    files = [model_path]
    model_directory = model_path.parent.resolve()
    for location in sorted(_external_locations(model_path)):
        external_path = (model_path.parent / location).resolve()
        if model_directory not in external_path.parents:
            raise ValueError(f"ONNX external data escapes its artifact directory: {location}")
        files.append(external_path)
    entries = []
    for path in files:
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"ONNX artifact file is missing or empty: {path}")
        entries.append(
            {
                "path": path.resolve().relative_to(project_root.resolve()).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "files": entries,
        "total_bytes": sum(entry["bytes"] for entry in entries),
    }


def _cached_names() -> tuple[list[str], list[str], dict[str, dict[int, str]]]:
    input_names = ["input_ids", "attention_mask"]
    output_names = ["logits"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch", 1: "current_sequence"},
        "attention_mask": {0: "batch", 1: "total_sequence"},
        "logits": {0: "batch", 1: "current_sequence"},
    }
    for index in range(LAYER_COUNT):
        for kind in ("key", "value"):
            past = f"past.{index}.{kind}"
            present = f"present.{index}.{kind}"
            input_names.append(past)
            output_names.append(present)
            dynamic_axes[past] = {0: "batch", 2: "past_sequence"}
            dynamic_axes[present] = {0: "batch", 2: "total_sequence"}
    return input_names, output_names, dynamic_axes


def export_cached_model(snapshot_path: Path, output_path: Path) -> None:
    from transformers import AutoModelForCausalLM

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_path,
        local_files_only=True,
        dtype=torch.float32,
    ).eval()
    if (
        int(model.config.num_hidden_layers) != LAYER_COUNT
        or int(model.config.num_attention_heads) != ATTENTION_HEADS
        or int(model.config.hidden_size) // ATTENTION_HEADS != HEAD_DIM
    ):
        raise ValueError("Pinned Pythia architecture no longer matches the cached ONNX adapter")
    wrapper = CachedLogitsExport(model).eval()
    sample_ids = torch.tensor([[11, 12]], dtype=torch.long)
    sample_mask = torch.ones((1, 3), dtype=torch.long)
    sample_past = [
        torch.zeros((1, ATTENTION_HEADS, 1, HEAD_DIM), dtype=torch.float32)
        for _ in range(LAYER_COUNT * 2)
    ]
    input_names, output_names, dynamic_axes = _cached_names()
    temporary = output_path.with_name(f".{output_path.name}.exporting")
    temporary.unlink(missing_ok=True)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                wrapper,
                (sample_ids, sample_mask, *sample_past),
                str(temporary),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
        del wrapper, model
        gc.collect()


def validate_cached_model(model_path: Path, *, threads: int) -> dict[str, Any]:
    onnx.checker.check_model(str(model_path))
    model = onnx.load(str(model_path), load_external_data=False)
    expected_inputs, expected_outputs, _ = _cached_names()
    if [item.name for item in model.graph.input] != expected_inputs:
        raise ValueError("Cached ONNX graph inputs do not match the frozen schema")
    if [item.name for item in model.graph.output] != expected_outputs:
        raise ValueError("Cached ONNX graph outputs do not match the frozen schema")

    session = create_cpu_session(str(model_path), threads=threads)
    ids = np.array([[11, 12, 13, 14]], dtype=np.int64)
    feed: dict[str, np.ndarray] = {
        "input_ids": ids,
        "attention_mask": np.ones_like(ids, dtype=np.int64),
    }
    for index in range(LAYER_COUNT):
        for kind in ("key", "value"):
            feed[f"past.{index}.{kind}"] = np.empty(
                (1, ATTENTION_HEADS, 0, HEAD_DIM), dtype=np.float32
            )
    outputs = session.run(None, feed)
    if outputs[0].shape != (1, 4, 50_304):
        raise ValueError("Cached ONNX graph returned an invalid logits shape")
    if any(output.shape != (1, ATTENTION_HEADS, 4, HEAD_DIM) for output in outputs[1:]):
        raise ValueError("Cached ONNX graph did not grow its empty KV cache")
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise ValueError(f"Cached ONNX validation used unexpected providers: {providers}")
    return {
        "inputs": len(expected_inputs),
        "outputs": len(expected_outputs),
        "providers": providers,
        "zero_length_past_validated": True,
    }


def ensure_reference_model(
    *,
    snapshot_path: Path,
    model_path: Path,
    threads: int,
) -> dict[str, Any]:
    try:
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        runtime_validation = validate_cached_model(model_path, threads=threads)
    except (FileNotFoundError, ValueError, onnx.checker.ValidationError):
        if model_path.parent.exists():
            shutil.rmtree(model_path.parent)
        model_path.parent.mkdir(parents=True)
        export_cached_model(snapshot_path, model_path)
        runtime_validation = validate_cached_model(model_path, threads=threads)
    model = onnx.load(str(model_path), load_external_data=False)
    weight_nodes = discover_weight_matmuls(model)
    if len(weight_nodes) != 49:
        raise ValueError(f"Pinned Pythia export exposed {len(weight_nodes)} weight MatMuls, expected 49")
    audit = audit_reference_graph(model, weight_nodes)
    audit["runtime_validation"] = runtime_validation
    return audit


def _reset_directory(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)


def _quantize_int4(
    source: Path,
    output: Path,
    *,
    excluded_nodes: Iterable[str] = (),
) -> None:
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

    quantizer = MatMul4BitsQuantizer(
        str(source),
        block_size=128,
        is_symmetric=True,
        accuracy_level=4,
        nodes_to_exclude=list(excluded_nodes),
        op_types_to_quantize=("MatMul",),
        quant_axes=(("MatMul", 0),),
    )
    quantizer.process()
    quantizer.model.save_model_to_file(str(output), use_external_data_format=True)


def _quantize_int8(
    source: Path,
    output: Path,
    *,
    included_nodes: Iterable[str],
) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        str(source),
        str(output),
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QInt8,
        nodes_to_quantize=list(included_nodes),
        op_types_to_quantize=["MatMul"],
        use_external_data_format=True,
        extra_options={"MatMulConstBOnly": True},
    )


def build_quantized_variants(
    reference_path: Path,
    artifact_root: Path,
) -> dict[str, dict[str, Any]]:
    root_logger = logging.getLogger()
    previous_root_level = root_logger.level
    root_logger.setLevel(logging.WARNING)
    logging.getLogger("onnxruntime.quantization.matmul_4bits_quantizer").setLevel(logging.WARNING)
    source = onnx.load(str(reference_path), load_external_data=False)
    weight_nodes = discover_weight_matmuls(source)
    uniform4 = uniform_schedule(weight_nodes, "int4")
    uniform8 = uniform_schedule(weight_nodes, "int8")
    mixed = classify_mixed_schedule(weight_nodes, layer_count=LAYER_COUNT)
    schedules = {
        "uniform-int4": uniform4,
        "uniform-int8": uniform8,
        "mixed-edge8-interior4": mixed,
    }

    try:
        int4_dir = artifact_root / "uniform-int4"
        _reset_directory(int4_dir)
        _quantize_int4(reference_path, int4_dir / "model.onnx")

        int8_dir = artifact_root / "uniform-int8"
        _reset_directory(int8_dir)
        _quantize_int8(reference_path, int8_dir / "model.onnx", included_nodes=weight_nodes)

        mixed_dir = artifact_root / "mixed-edge8-interior4"
        _reset_directory(mixed_dir)
        stage = mixed_dir / "stage-int4.onnx"
        edge_nodes = [name for name, precision in mixed.items() if precision == "int8"]
        _quantize_int4(reference_path, stage, excluded_nodes=edge_nodes)
        _quantize_int8(stage, mixed_dir / "model.onnx", included_nodes=edge_nodes)
        for path in mixed_dir.glob("stage-int4.onnx*"):
            path.unlink()
    finally:
        root_logger.setLevel(previous_root_level)

    receipts: dict[str, dict[str, Any]] = {}
    for variant_id, schedule in schedules.items():
        model_path = artifact_root / variant_id / "model.onnx"
        model = onnx.load(str(model_path), load_external_data=False)
        receipts[variant_id] = {
            "model_path": model_path,
            "schedule": schedule,
            "capability_audit": audit_quantized_graph(model, schedule),
        }
    return receipts
