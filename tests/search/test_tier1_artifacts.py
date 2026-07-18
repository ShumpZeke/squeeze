import onnx
from onnx import helper
import pytest

from squeeze.search.tier1 import INT4_256, INT8
from squeeze.search.tier1_artifacts import audit_tier1_graph, quantization_passes


def _model(*nodes):
    return helper.make_model(helper.make_graph(list(nodes), "test", [], []))


def test_operator_audit_checks_real_precision_and_block_size() -> None:
    model = _model(
        helper.make_node(
            "MatMulNBits",
            [],
            [],
            name="weight-a_Q4",
            domain="com.microsoft",
            bits=4,
            block_size=256,
        ),
        helper.make_node("MatMulInteger", [], [], name="weight-b_quant"),
    )

    audit = audit_tier1_graph(model, {"weight-a": INT4_256, "weight-b": INT8})

    assert audit["accepted"] is True
    assert audit["scheduled_counts"] == {"int4-block128": 0, "int4-block256": 1, "int8": 1}
    assert audit["dense_fallback_credit"] is False


def test_operator_audit_rejects_wrong_block_size_or_dense_fallback() -> None:
    wrong = _model(
        helper.make_node(
            "MatMulNBits",
            [],
            [],
            name="weight-a_Q4",
            domain="com.microsoft",
            bits=4,
            block_size=128,
        )
    )
    with pytest.raises(ValueError, match="block size"):
        audit_tier1_graph(wrong, {"weight-a": INT4_256})

    dense = _model(helper.make_node("MatMul", [], [], name="weight-a"))
    with pytest.raises(ValueError, match="dense fallback"):
        audit_tier1_graph(dense, {"weight-a": INT4_256})


def test_quantization_passes_are_deterministic_and_cover_every_node() -> None:
    mapping = {"b": INT8, "a": INT4_256, "c": INT4_256}

    assert quantization_passes(mapping) == (
        ("int4", 256, ("a", "c")),
        ("int8", None, ("b",)),
    )
