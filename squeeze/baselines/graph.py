from __future__ import annotations

from collections import Counter
import re
from typing import Any

import onnx


LAYER_PATTERN = re.compile(r"/layers\.(\d+)/")


def discover_weight_matmuls(model: onnx.ModelProto) -> list[str]:
    initializers = {initializer.name for initializer in model.graph.initializer}
    names = [
        node.name
        for node in model.graph.node
        if node.op_type == "MatMul"
        and len(node.input) > 1
        and node.input[1] in initializers
        and node.name
    ]
    if len(names) != len(set(names)):
        raise ValueError("ONNX graph contains duplicate constant-weight MatMul names")
    return names


def classify_mixed_schedule(weight_nodes: list[str], *, layer_count: int) -> dict[str, str]:
    if layer_count < 2:
        raise ValueError("Mixed schedule requires at least two model layers")
    schedule: dict[str, str] = {}
    for name in weight_nodes:
        match = LAYER_PATTERN.search(name)
        if match is None:
            schedule[name] = "int8"
            continue
        layer_index = int(match.group(1))
        if not 0 <= layer_index < layer_count:
            raise ValueError(f"Weight node names an out-of-range layer: {name}")
        schedule[name] = "int8" if layer_index in {0, layer_count - 1} else "int4"
    return schedule


def uniform_schedule(weight_nodes: list[str], precision: str) -> dict[str, str]:
    if precision not in {"int4", "int8"}:
        raise ValueError(f"Unsupported uniform baseline precision: {precision}")
    return {name: precision for name in weight_nodes}


def audit_reference_graph(model: onnx.ModelProto, weight_nodes: list[str]) -> dict[str, Any]:
    operator_counts = Counter(node.op_type for node in model.graph.node)
    graph_names = {node.name for node in model.graph.node}
    missing = [name for name in weight_nodes if name not in graph_names]
    if missing:
        raise ValueError(f"Reference graph lost constant-weight MatMul nodes: {missing}")
    return {
        "accepted": True,
        "expected_runtime": "onnxruntime:CPUExecutionProvider",
        "operator_counts": dict(sorted(operator_counts.items())),
        "scheduled_counts": {"fp32": len(weight_nodes)},
        "scheduled_weight_nodes": list(weight_nodes),
    }


def audit_quantized_graph(
    model: onnx.ModelProto,
    expected_schedule: dict[str, str],
) -> dict[str, Any]:
    if not expected_schedule:
        raise ValueError("Quantized graph audit requires a non-empty schedule")
    nodes_by_name = {node.name: node for node in model.graph.node if node.name}
    if len(nodes_by_name) != len([node for node in model.graph.node if node.name]):
        raise ValueError("Quantized ONNX graph contains duplicate node names")

    failures: list[str] = []
    for source_name, precision in expected_schedule.items():
        if source_name in nodes_by_name and nodes_by_name[source_name].op_type == "MatMul":
            failures.append(f"dense fallback remained for {source_name}")
            continue
        if precision == "int4":
            expected_name, expected_type = source_name + "_Q4", "MatMulNBits"
        elif precision == "int8":
            expected_name, expected_type = source_name + "_quant", "MatMulInteger"
        else:
            raise ValueError(f"Unsupported scheduled precision: {precision}")
        replacement = nodes_by_name.get(expected_name)
        if replacement is None or replacement.op_type != expected_type:
            failures.append(f"missing {expected_type} replacement for {source_name}")
    if failures:
        raise ValueError("Quantized graph has a dense fallback or missing kernel: " + "; ".join(failures))

    operator_counts = Counter(node.op_type for node in model.graph.node)
    scheduled_counts = Counter(expected_schedule.values())
    if operator_counts["MatMulNBits"] < scheduled_counts["int4"]:
        raise ValueError("Quantized graph contains fewer MatMulNBits kernels than scheduled")
    if operator_counts["MatMulInteger"] < scheduled_counts["int8"]:
        raise ValueError("Quantized graph contains fewer MatMulInteger kernels than scheduled")
    return {
        "accepted": True,
        "dense_fallback_credit": False,
        "expected_runtime": "onnxruntime:CPUExecutionProvider",
        "operator_counts": dict(sorted(operator_counts.items())),
        "scheduled_counts": {
            "int4": int(scheduled_counts["int4"]),
            "int8": int(scheduled_counts["int8"]),
        },
        "scheduled_weight_nodes": dict(sorted(expected_schedule.items())),
    }
