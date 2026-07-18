import random

from squeeze.search.tier1 import (
    INT4_128,
    INT4_256,
    INT8,
    build_schedule,
    mutate_random,
    pythia_weight_layout,
    schedule_assignments,
    schedule_to_node_specs,
    seeded_schedules,
)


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
