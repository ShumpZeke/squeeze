from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from squeeze.baselines.graph import (
    audit_quantized_graph,
    classify_mixed_schedule,
    discover_weight_matmuls,
)


def _source_graph() -> onnx.ModelProto:
    nodes = [
        helper.make_node("MatMul", ["x", "w0"], ["a"], name="/layers.0/dense/MatMul"),
        helper.make_node("MatMul", ["a", "w1"], ["b"], name="/layers.1/dense/MatMul"),
        helper.make_node("MatMul", ["b", "activation"], ["c"], name="/attention/MatMul"),
        helper.make_node("MatMul", ["c", "head"], ["y"], name="/embed_out/MatMul"),
    ]
    initializers = [
        helper.make_tensor(name, TensorProto.FLOAT, [2, 2], [1.0, 0.0, 0.0, 1.0])
        for name in ("w0", "w1", "head")
    ]
    graph = helper.make_graph(
        nodes,
        "source",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("activation", TensorProto.FLOAT, [2, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializers,
    )
    return helper.make_model(graph)


def _mixed_graph(*, leave_dense_fallback: bool = False) -> onnx.ModelProto:
    edge_type = "MatMul" if leave_dense_fallback else "MatMulInteger"
    edge_name = "/layers.0/dense/MatMul" if leave_dense_fallback else "/layers.0/dense/MatMul_quant"
    nodes = [
        helper.make_node(edge_type, ["x", "q0"], ["a"], name=edge_name),
        helper.make_node(
            "MatMulNBits",
            ["a", "q1", "s1"],
            ["b"],
            name="/layers.1/dense/MatMul_Q4",
            domain="com.microsoft",
        ),
        helper.make_node("MatMul", ["b", "activation"], ["c"], name="/attention/MatMul"),
        helper.make_node("MatMulInteger", ["c", "qh"], ["y"], name="/embed_out/MatMul_quant"),
    ]
    graph = helper.make_graph(
        nodes,
        "mixed",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            helper.make_tensor_value_info("activation", TensorProto.FLOAT, [2, 2]),
            helper.make_tensor_value_info("q0", TensorProto.INT8, [2, 2]),
            helper.make_tensor_value_info("q1", TensorProto.UINT8, [2, 1, 64]),
            helper.make_tensor_value_info("s1", TensorProto.FLOAT, [2]),
            helper.make_tensor_value_info("qh", TensorProto.INT8, [2, 2]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [1, 2])],
    )
    return helper.make_model(graph)


def test_weight_discovery_ignores_activation_matmuls() -> None:
    names = discover_weight_matmuls(_source_graph())

    assert names == [
        "/layers.0/dense/MatMul",
        "/layers.1/dense/MatMul",
        "/embed_out/MatMul",
    ]


def test_mixed_schedule_keeps_edges_int8_and_interior_int4() -> None:
    schedule = classify_mixed_schedule(discover_weight_matmuls(_source_graph()), layer_count=2)

    assert schedule == {
        "/layers.0/dense/MatMul": "int8",
        "/layers.1/dense/MatMul": "int8",
        "/embed_out/MatMul": "int8",
    }

    names = [f"/layers.{index}/dense/MatMul" for index in range(12)] + ["/embed_out/MatMul"]
    full = classify_mixed_schedule(names, layer_count=12)
    assert sum(value == "int4" for value in full.values()) == 10
    assert sum(value == "int8" for value in full.values()) == 3


def test_operator_audit_accepts_exact_mixed_replacements() -> None:
    expected = {
        "/layers.0/dense/MatMul": "int8",
        "/layers.1/dense/MatMul": "int4",
        "/embed_out/MatMul": "int8",
    }

    receipt = audit_quantized_graph(_mixed_graph(), expected)

    assert receipt["accepted"] is True
    assert receipt["scheduled_counts"] == {"int4": 1, "int8": 2}
    assert receipt["operator_counts"]["MatMul"] == 1


def test_operator_audit_rejects_dense_fallback_for_scheduled_weight() -> None:
    expected = {
        "/layers.0/dense/MatMul": "int8",
        "/layers.1/dense/MatMul": "int4",
        "/embed_out/MatMul": "int8",
    }

    with pytest.raises(ValueError, match="dense fallback"):
        audit_quantized_graph(_mixed_graph(leave_dense_fallback=True), expected)
