import hashlib
import json
from pathlib import Path

import pytest

from squeeze.meta_optimizer.dataset import (
    assign_lineage_splits,
    append_active_observations,
    extract_onnx_trajectories,
    write_dataset,
)


def _schedule(fingerprint: str, actions: tuple[str, str]) -> dict:
    def operation(action: str) -> dict:
        if action == "int8-dynamic":
            return {
                "backend": "onnx-dynamic-int8",
                "op": "quant-k-bit",
                "order": 0,
                "strength": {"bits": 8, "family": "dynamic"},
            }
        block_size = int(action.rsplit("block", 1)[1])
        return {
            "backend": "onnx-matmul-nbits",
            "op": "quant-k-bit",
            "order": 0,
            "strength": {
                "bits": 4,
                "block_size": block_size,
                "family": "blockwise",
            },
        }

    return {
        "schema_version": 1,
        "model_id": "EleutherAI/pythia-160m",
        "model_revision": "model-revision",
        "tokenizer_revision": "tokenizer-revision",
        "target_runtime": "onnxruntime-cpu",
        "blocks": [
            {"path": "layer.0", "operations": [operation(actions[0])]},
            {"path": "layer.1", "operations": [operation(actions[1])]},
        ],
        "test_fingerprint": fingerprint,
    }


def _evaluation(
    fingerprint: str,
    *,
    parent: str | None,
    arm: str,
    fitness: float,
    actions: tuple[str, str] = ("int4-block256", "int8-dynamic"),
    include_speed: bool = True,
) -> dict:
    metrics = {
        "artifact_bytes": 1000 + int(fitness * 10),
        "fitness": fitness,
        "kl_divergence": 1.0 - fitness / 10,
    }
    if include_speed:
        metrics["tok_per_s"] = 100.0 + fitness
    return {
        "arm": arm,
        "parent_fingerprint": parent,
        "schedule_fingerprint": fingerprint,
        "schedule": _schedule(fingerprint, actions),
        "node_specs": {
            "/inner/layer.0/MatMul": actions[0],
            "/inner/layer.1/MatMul": actions[1],
        },
        "capability_audit": {"accepted": True},
        "metrics": metrics,
    }


def _report(evaluations: list[dict]) -> dict:
    return {
        "schema_version": 2,
        "milestone": "M6",
        "model": {
            "id": "EleutherAI/pythia-160m",
            "revision": "model-revision",
        },
        "evaluation_identity": "evaluator-identity",
        "dataset": {"probe_sha256": "probe-hash"},
        "provenance": {"source_commit": "a" * 40},
        "evaluations": evaluations,
    }


def _write_report(path: Path, evaluations: list[dict]) -> None:
    path.write_text(json.dumps(_report(evaluations)), encoding="utf-8")


def test_extracts_lineage_and_partial_labels_without_fabricating(tmp_path: Path) -> None:
    report = tmp_path / "tier1.json"
    _write_report(
        report,
        [
            _evaluation("root-a", parent=None, arm="seed", fitness=0.1),
            _evaluation(
                "child-a",
                parent="root-a",
                arm="local-llm",
                fitness=0.3,
                include_speed=False,
            ),
        ],
    )

    records = extract_onnx_trajectories(report)

    assert len(records) == 2
    child = next(record for record in records if record.schedule_fingerprint == "child-a")
    assert child.lineage["root_fingerprint"] == "root-a"
    assert child.lineage["parent_fingerprint"] == "root-a"
    assert child.action_tokens == ("int4-block256", "int8-dynamic")
    assert child.outcomes["fitness"] == pytest.approx(0.3)
    assert child.label_mask["fitness"] is True
    assert child.outcomes["tok_per_s"] is None
    assert child.label_mask["tok_per_s"] is False
    assert child.source["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert child.target["evaluation_identity"] == "evaluator-identity"


def test_deduplicates_identical_observations_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    identical = _evaluation("same", parent=None, arm="seed", fitness=0.2)
    report = tmp_path / "identical.json"
    _write_report(report, [identical, identical])
    assert len(extract_onnx_trajectories(report)) == 1

    conflict = _evaluation("same", parent=None, arm="seed", fitness=0.8)
    _write_report(report, [identical, conflict])
    with pytest.raises(ValueError, match="conflicting duplicate"):
        extract_onnx_trajectories(report)


def test_grouped_split_never_leaks_parent_lineage_and_is_deterministic(
    tmp_path: Path,
) -> None:
    report = tmp_path / "tier1.json"
    evaluations = []
    for root_index, family_size in enumerate((5, 4, 3, 2, 1)):
        root = f"root-{root_index}"
        evaluations.append(_evaluation(root, parent=None, arm="seed", fitness=0.0))
        parent = root
        for child_index in range(1, family_size):
            child = f"{root}-child-{child_index}"
            evaluations.append(
                _evaluation(child, parent=parent, arm="random", fitness=float(child_index))
            )
            parent = child
    _write_report(report, evaluations)
    records = extract_onnx_trajectories(report)

    first = assign_lineage_splits(records, seed=1729)
    second = assign_lineage_splits(tuple(reversed(records)), seed=1729)

    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}
    by_root: dict[str, set[str]] = {}
    for record in records:
        by_root.setdefault(record.lineage["root_fingerprint"], set()).add(
            first[record.example_id]
        )
    assert all(len(splits) == 1 for splits in by_root.values())


def test_write_dataset_emits_content_bound_jsonl_and_manifest(tmp_path: Path) -> None:
    report = tmp_path / "tier1.json"
    _write_report(
        report,
        [
            _evaluation(f"root-{index}", parent=None, arm="seed", fitness=index / 10)
            for index in range(6)
        ],
    )
    output = tmp_path / "trajectories.jsonl"
    manifest_path = tmp_path / "trajectories.manifest.json"

    manifest = write_dataset(
        source_report=report,
        output_path=output,
        manifest_path=manifest_path,
        split_seed=1729,
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6
    assert manifest["schema_version"] == 1
    assert manifest["records"] == 6
    assert sum(manifest["split_counts"].values()) == 6
    assert manifest["source"]["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert manifest["dataset_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert all(row["schema_version"] == 1 for row in rows)
    assert all(row["split"] in {"train", "validation", "test"} for row in rows)


def test_active_observations_inherit_parent_lineage_split(tmp_path: Path) -> None:
    source = tmp_path / "tier1.json"
    _write_report(
        source,
        [
            _evaluation(f"root-{index}", parent=None, arm="seed", fitness=index / 10)
            for index in range(6)
        ],
    )
    base = tmp_path / "base.jsonl"
    base_manifest = tmp_path / "base.manifest.json"
    write_dataset(
        source_report=source,
        output_path=base,
        manifest_path=base_manifest,
        split_seed=1729,
    )
    base_rows = [json.loads(line) for line in base.read_text(encoding="utf-8").splitlines()]
    parent = base_rows[0]
    active_evaluation = _evaluation(
        "active-child",
        parent=parent["action"]["schedule_fingerprint"],
        arm="learned",
        fitness=0.9,
    )
    active = tmp_path / "active.json"
    active.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evaluator_identity": "evaluator-identity",
                "evaluations": [active_evaluation],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "round2.jsonl"
    manifest = tmp_path / "round2.manifest.json"

    receipt = append_active_observations(
        base_dataset_path=base,
        base_manifest_path=base_manifest,
        active_report_path=active,
        output_path=output,
        manifest_path=manifest,
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    child = next(row for row in rows if row["action"]["schedule_fingerprint"] == "active-child")
    assert child["split"] == parent["split"]
    assert child["split_group_id"] == parent["split_group_id"]
    assert child["lineage"]["root_fingerprint"] == parent["lineage"]["root_fingerprint"]
    assert receipt["records"] == 7
    assert receipt["added_records"] == 1
