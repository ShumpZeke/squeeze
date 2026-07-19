import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from squeeze.meta_optimizer.training import (
    ExperimentConfig,
    ModelConfig,
    ObjectiveConfig,
    TrainingConfig,
    _load_data,
    _sample_batch,
    load_experiment_config,
    train_experiment,
)


def _write_dataset(root: Path) -> tuple[Path, Path]:
    dataset = root / "trajectories.jsonl"
    manifest = root / "trajectories.manifest.json"
    rows = []
    splits = ["train"] * 8 + ["validation"] * 3 + ["test"] * 3
    actions = ("int4-block128", "int4-block256", "int8-dynamic")
    for index, split in enumerate(splits):
        score = float(index % 7) / 6.0
        tokens = [actions[(index + offset) % len(actions)] for offset in range(4)]
        rows.append(
            {
                "schema_version": 1,
                "example_id": f"example-{index}",
                "split_group_id": f"group-{index}",
                "split": split,
                "source": {"sha256": "source"},
                "target": {"evaluation_identity": "eval"},
                "lineage": {
                    "arm": "local-llm" if index % 2 else "random",
                    "parent_fingerprint": None,
                    "root_fingerprint": f"root-{index}",
                },
                "action": {"schedule_fingerprint": f"schedule-{index}"},
                "action_tokens": tokens,
                "outcome": {
                    "artifact_bytes": 2000 - index * 10,
                    "kl_divergence": 1.0 - score / 2,
                    "tok_per_s": 100.0 + index,
                    "fitness": score,
                    "perplexity_degradation_percent": None,
                    "hard_rejected": False,
                    "rejection_reasons": [],
                },
                "label_mask": {
                    "artifact_bytes": True,
                    "kl_divergence": True,
                    "tok_per_s": True,
                    "fitness": True,
                    "perplexity_degradation_percent": False,
                },
            }
        )
    payload = ("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n").encode()
    dataset.write_bytes(payload)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "records": len(rows),
                "dataset_sha256": hashlib.sha256(payload).hexdigest(),
                "split_counts": {"train": 8, "validation": 3, "test": 3},
            }
        ),
        encoding="utf-8",
    )
    return dataset, manifest


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            d_model=24,
            nhead=4,
            encoder_layers=1,
            dim_feedforward=48,
            dropout=0.0,
        ),
        training=TrainingConfig(
            seed=1729,
            total_steps=6,
            batch_size=4,
            learning_rate=0.002,
            weight_decay=0.0,
            warmup_steps=1,
            mask_probability=0.25,
            synthetic_probability=0.0,
            checkpoint_interval=1,
            device="cpu",
            dtype="float32",
            arm="full",
        ),
        objective=ObjectiveConfig(
            metric_weight=1.0,
            masked_weight=0.5,
            ranking_weight=0.25,
            ranking_margin=0.0,
        ),
    )


def test_interrupted_resume_matches_uninterrupted_tensor_hash(tmp_path: Path) -> None:
    dataset, manifest = _write_dataset(tmp_path)
    uninterrupted = train_experiment(
        config=_config(),
        dataset_path=dataset,
        manifest_path=manifest,
        run_dir=tmp_path / "uninterrupted",
    )
    partial = train_experiment(
        config=_config(),
        dataset_path=dataset,
        manifest_path=manifest,
        run_dir=tmp_path / "resumed",
        stop_after=3,
    )
    assert partial["global_step"] == 3

    resumed = train_experiment(
        config=_config(),
        dataset_path=dataset,
        manifest_path=manifest,
        run_dir=tmp_path / "resumed",
        resume=True,
    )

    assert uninterrupted["global_step"] == resumed["global_step"] == 6
    assert resumed["resume_count"] == 1
    assert uninterrupted["model_tensor_sha256"] == resumed["model_tensor_sha256"]
    assert uninterrupted["optimizer_tensor_sha256"] == resumed["optimizer_tensor_sha256"]
    assert resumed["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert resumed["checkpoint"]["latest_step"] == 6
    assert set(resumed["evaluation"]) == {"validation", "test"}


def test_resume_refuses_dataset_drift(tmp_path: Path) -> None:
    dataset, manifest = _write_dataset(tmp_path)
    train_experiment(
        config=_config(),
        dataset_path=dataset,
        manifest_path=manifest,
        run_dir=tmp_path / "run",
        stop_after=2,
    )
    dataset.write_text(dataset.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="dataset hash"):
        train_experiment(
            config=_config(),
            dataset_path=dataset,
            manifest_path=manifest,
            run_dir=tmp_path / "run",
            resume=True,
        )


def test_config_loader_is_fail_closed_and_resolves_data_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "smoke.toml"
    config_path.write_text(
        """
schema_version = 1

[data]
dataset_path = "data/trajectories.jsonl"
manifest_path = "data/trajectories.manifest.json"
run_dir = "runs/full"

[model]
d_model = 32
nhead = 4
encoder_layers = 2
dim_feedforward = 64
dropout = 0.0

[training]
seed = 1729
total_steps = 10
batch_size = 4
learning_rate = 0.001
weight_decay = 0.0
warmup_steps = 1
mask_probability = 0.2
synthetic_probability = 0.0
checkpoint_interval = 2
device = "cpu"
dtype = "float32"
arm = "full"

[objective]
metric_weight = 1.0
masked_weight = 0.5
ranking_weight = 0.25
ranking_margin = 0.0
""".strip(),
        encoding="utf-8",
    )

    loaded, paths = load_experiment_config(config_path)
    assert loaded.model.d_model == 32
    assert loaded.training.fitness_aggregation == "observation"
    assert paths["dataset_path"] == tmp_path / "data" / "trajectories.jsonl"
    assert paths["run_dir"] == tmp_path / "runs" / "full"

    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "\nunknown = true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown objective keys"):
        load_experiment_config(config_path)


def test_zero_data_rows_supply_masked_targets_but_never_fake_metrics(
    tmp_path: Path,
) -> None:
    import torch

    dataset, manifest = _write_dataset(tmp_path)
    data, _ = _load_data(dataset, manifest)
    generator = torch.Generator().manual_seed(7)

    batch = _sample_batch(
        data,
        batch_size=8,
        mask_probability=0.25,
        synthetic_probability=1.0,
        generator=generator,
        device=torch.device("cpu"),
    )

    assert batch.masked_action_targets.ne(-100).any()
    assert not batch.metric_mask.any()
    assert not batch.fitness_mask.any()


def test_minimum_by_action_fitness_aggregation_is_train_only(tmp_path: Path) -> None:
    dataset, manifest = _write_dataset(tmp_path)

    observed, _ = _load_data(dataset, manifest)
    robust, _ = _load_data(
        dataset,
        manifest,
        fitness_aggregation="minimum-by-action",
    )

    # Rows 0, 3, and 6 have identical action sequences in the training split.
    assert [float(observed.fitness[index]) for index in (0, 3, 6)] == pytest.approx(
        [0.0, 0.5, 1.0]
    )
    assert [float(robust.fitness[index]) for index in (0, 3, 6)] == pytest.approx(
        [0.0, 0.0, 0.0]
    )
    # Held-out targets are never rewritten using training observations.
    assert float(robust.fitness[8]) == pytest.approx(float(observed.fitness[8]))


def test_preference_training_is_fail_closed_below_250_real_evaluations(
    tmp_path: Path,
) -> None:
    dataset, manifest = _write_dataset(tmp_path)
    base = _config()
    preference = replace(
        base,
        objective=replace(
            base.objective,
            preference_weight=0.25,
            preference_margin=0.0,
            preference_temperature=1.0,
        ),
    )

    with pytest.raises(ValueError, match="at least 250 unique real evaluations"):
        train_experiment(
            config=preference,
            dataset_path=dataset,
            manifest_path=manifest,
            run_dir=tmp_path / "preference",
        )
