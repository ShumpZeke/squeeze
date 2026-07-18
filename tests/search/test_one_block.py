import random

import pytest

from squeeze.genome import default_pythia_layout
from squeeze.search.one_block import (
    Stage1Measurement,
    build_one_block_anchor,
    one_block_candidates,
    run_one_block_search,
    schedule_to_onnx_precisions,
    stage1_fitness,
)


def test_candidates_protect_exactly_one_transformer_block_and_fix_head_int8() -> None:
    layout = default_pythia_layout()
    anchor = build_one_block_anchor(layout)
    candidates = one_block_candidates(anchor, layout)

    assert len(candidates) == 12
    assert len({candidate.fingerprint() for candidate in candidates}) == 12
    for candidate in candidates:
        protected = [
            path
            for path in layout.block_paths
            if candidate.block(path).operations[0].strength["bits"] == 8
        ]
        assert len(protected) == 1
        assert candidate.block("embed_out").operations[0].strength["bits"] == 8


@pytest.mark.parametrize("seed", [1, 7, 1729, 9999])
def test_seeded_search_rediscovers_known_sensitive_block(seed: int) -> None:
    layout = default_pythia_layout()

    def evaluate(schedule):
        protected = next(
            index
            for index, path in enumerate(layout.block_paths)
            if schedule.block(path).operations[0].strength["bits"] == 8
        )
        kl = 0.01 if protected == 7 else 0.5 + protected / 100
        return Stage1Measurement(artifact_bytes=250_000_000, kl_divergence=kl)

    result = run_one_block_search(layout=layout, evaluate=evaluate, seed=seed, size_fp16_bytes=374_998_696)

    assert result.champion.protected_block == "gpt_neox.layers.7"
    assert len(result.evaluations) == 12
    assert {item.protected_block for item in result.evaluations} == set(layout.block_paths)


def test_schedule_maps_every_weight_node_to_a_real_precision() -> None:
    layout = default_pythia_layout()
    candidate = one_block_candidates(build_one_block_anchor(layout), layout)[3]
    node_names = [
        f"/inner/gpt_neox/layers.{layer}/attention/query_key_value/MatMul"
        for layer in range(12)
    ] + ["/inner/embed_out/MatMul"]

    mapping = schedule_to_onnx_precisions(candidate, node_names)

    assert mapping["/inner/gpt_neox/layers.3/attention/query_key_value/MatMul"] == "int8"
    assert mapping["/inner/gpt_neox/layers.2/attention/query_key_value/MatMul"] == "int4"
    assert mapping["/inner/embed_out/MatMul"] == "int8"


def test_fitness_uses_actual_bytes_and_kl() -> None:
    expected = 1.0 - 0.5
    assert stage1_fitness(400, 200, 0.25, capability_valid=True) == pytest.approx(expected)

