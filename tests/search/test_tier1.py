import math
import random

from squeeze.search.tier1 import (
    INT4_128,
    INT4_256,
    INT8,
    build_schedule,
    full_fitness,
    mutate_random,
    pythia_weight_layout,
    schedule_assignments,
    schedule_to_node_specs,
    seeded_schedules,
)


def test_full_fitness_hard_rejects_excess_perplexity_or_invalid_runtime() -> None:
    accepted = full_fitness(
        source_bytes=400,
        artifact_bytes=200,
        candidate_tok_per_s=120.0,
        reference_tok_per_s=100.0,
        kl_divergence=0.1,
        candidate_perplexity=10.5,
        reference_perplexity=10.0,
        peak_ram_bytes=2_000,
        max_peak_ram_bytes=8_000,
        runtime_valid=True,
    )
    expected = math.log2(2) + 0.5 * math.log2(1.2) - 0.2 - 4.0
    assert accepted.fitness == expected
    assert accepted.hard_rejected is False
    assert accepted.rejection_reasons == ()

    ppl_reject = full_fitness(
        source_bytes=400,
        artifact_bytes=200,
        candidate_tok_per_s=120.0,
        reference_tok_per_s=100.0,
        kl_divergence=0.1,
        candidate_perplexity=11.01,
        reference_perplexity=10.0,
        peak_ram_bytes=2_000,
        max_peak_ram_bytes=8_000,
        runtime_valid=True,
    )
    assert ppl_reject.fitness == -math.inf
    assert ppl_reject.rejection_reasons == ("perplexity-degradation-over-10-percent",)

    runtime_reject = full_fitness(
        source_bytes=400,
        artifact_bytes=200,
        candidate_tok_per_s=120.0,
        reference_tok_per_s=100.0,
        kl_divergence=0.1,
        candidate_perplexity=10.0,
        reference_perplexity=10.0,
        peak_ram_bytes=2_000,
        max_peak_ram_bytes=8_000,
        runtime_valid=False,
    )
    assert runtime_reject.fitness == -math.inf
    assert runtime_reject.rejection_reasons == ("runtime-invalid",)


def test_full_fitness_hard_rejects_invalid_or_excessive_ram() -> None:
    for peak_ram in (-1, 8_001):
        result = full_fitness(
            source_bytes=400,
            artifact_bytes=200,
            candidate_tok_per_s=120.0,
            reference_tok_per_s=100.0,
            kl_divergence=0.1,
            candidate_perplexity=10.0,
            reference_perplexity=10.0,
            peak_ram_bytes=peak_ram,
            max_peak_ram_bytes=8_000,
            runtime_valid=True,
        )
        assert result.fitness == -math.inf
        assert result.hard_rejected is True


def test_weight_layout_covers_all_49_exported_weights() -> None:
    layout = pythia_weight_layout()

    assert len(layout) == 49
    assert len(set(layout)) == 49
    assert "gpt_neox.layers.8.attention.query_key_value" in layout
    assert layout[-1] == "embed_out"


def test_seed_set_contains_non_uniform_pareto_candidate() -> None:
    seeds = seeded_schedules()
    assignments = [schedule_assignments(schedule) for schedule in seeds]

    assert any(set(item.values()) == {INT4_128} for item in assignments)
    assert any(set(item.values()) == {INT4_256} for item in assignments)
    assert any(
        item["gpt_neox.layers.8.attention.query_key_value"] == INT8
        and item["embed_out"] == INT4_256
        and set(item.values()) == {INT4_256, INT8}
        for item in assignments
    )


def test_random_mutation_changes_exactly_one_weight_target() -> None:
    parent = build_schedule({path: INT4_256 for path in pythia_weight_layout()})
    child = mutate_random(parent, random.Random(7))
    before = schedule_assignments(parent)
    after = schedule_assignments(child)

    assert sum(before[path] != after[path] for path in before) == 1


def test_schedule_maps_named_onnx_nodes_to_block_sizes_and_precisions() -> None:
    assignments = {path: INT4_256 for path in pythia_weight_layout()}
    assignments["gpt_neox.layers.8.attention.query_key_value"] = INT8
    schedule = build_schedule(assignments)
    nodes = []
    for path in pythia_weight_layout():
        if path == "embed_out":
            nodes.append("/inner/embed_out/MatMul")
        else:
            layer, role = path.split(".", 3)[2:]
            nodes.append(f"/inner/gpt_neox/layers.{layer}/{role.replace('.', '/')}/MatMul")

    mapping = schedule_to_node_specs(schedule, nodes)

    assert mapping["/inner/gpt_neox/layers.8/attention/query_key_value/MatMul"] == INT8
    assert mapping["/inner/gpt_neox/layers.8/attention/dense/MatMul"] == INT4_256
    assert mapping["/inner/embed_out/MatMul"] == INT4_256
