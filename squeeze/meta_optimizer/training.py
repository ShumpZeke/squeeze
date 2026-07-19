from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import tomllib
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor

from squeeze.meta_optimizer.model import (
    MetaOptimizerModel,
    MultiTaskBatch,
    compute_multitask_loss,
)


METRIC_FIELDS = ("artifact_bytes", "kl_divergence", "tok_per_s", "fitness")
PAD_TOKEN = "<pad>"
MASK_TOKEN = "<mask>"
MINIMUM_PREFERENCE_RECORDS = 250


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    nhead: int = 4
    encoder_layers: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.0


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 1729
    total_steps: int = 500
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 15
    mask_probability: float = 0.15
    synthetic_probability: float = 0.0
    checkpoint_interval: int = 25
    device: str = "cuda"
    dtype: str = "bfloat16"
    arm: str = "full"
    fitness_aggregation: str = "observation"


@dataclass(frozen=True)
class ObjectiveConfig:
    metric_weight: float = 1.0
    masked_weight: float = 0.5
    ranking_weight: float = 0.25
    ranking_margin: float = 0.0
    preference_weight: float = 0.0
    preference_margin: float = 0.0
    preference_temperature: float = 1.0


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig
    training: TrainingConfig
    objective: ObjectiveConfig


@dataclass(frozen=True)
class _PreparedData:
    rows: tuple[Mapping[str, object], ...]
    by_split: Mapping[str, tuple[int, ...]]
    vocab: Mapping[str, int]
    actions: Tensor
    metric_targets: Tensor
    metric_mask: Tensor
    fitness: Tensor
    fitness_mask: Tensor
    means: Tensor
    scales: Tensor
    max_nodes: int


def _strict_section(
    document: Mapping[str, object],
    name: str,
    allowed: set[str],
    *,
    optional: set[str] | None = None,
) -> Mapping[str, object]:
    section = document.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"missing {name} section")
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ValueError(f"unknown {name} keys: {', '.join(unknown)}")
    missing = sorted(allowed - set(section) - (optional or set()))
    if missing:
        raise ValueError(f"missing {name} keys: {', '.join(missing)}")
    return section


def load_experiment_config(
    config_path: Path,
) -> tuple[ExperimentConfig, dict[str, Path]]:
    config_path = Path(config_path).resolve()
    with config_path.open("rb") as handle:
        document = tomllib.load(handle)
    allowed_top = {"schema_version", "data", "model", "training", "objective"}
    unknown_top = sorted(set(document) - allowed_top)
    if unknown_top:
        raise ValueError(f"unknown top-level keys: {', '.join(unknown_top)}")
    if document.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")

    data = _strict_section(
        document,
        "data",
        {"dataset_path", "manifest_path", "run_dir"},
    )
    model_values = _strict_section(
        document,
        "model",
        {"d_model", "nhead", "encoder_layers", "dim_feedforward", "dropout"},
    )
    training_values = _strict_section(
        document,
        "training",
        {
            "seed",
            "total_steps",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "warmup_steps",
            "mask_probability",
            "synthetic_probability",
            "checkpoint_interval",
            "device",
            "dtype",
            "arm",
            "fitness_aggregation",
        },
        optional={"fitness_aggregation"},
    )
    objective_values = _strict_section(
        document,
        "objective",
        {
            "metric_weight",
            "masked_weight",
            "ranking_weight",
            "ranking_margin",
            "preference_weight",
            "preference_margin",
            "preference_temperature",
        },
        optional={
            "preference_weight",
            "preference_margin",
            "preference_temperature",
        },
    )
    try:
        config = ExperimentConfig(
            model=ModelConfig(**model_values),
            training=TrainingConfig(**training_values),
            objective=ObjectiveConfig(**objective_values),
        )
    except TypeError as exc:
        raise ValueError(f"invalid experiment config: {exc}") from exc
    if config.training.total_steps < 1 or config.training.batch_size < 1:
        raise ValueError("total_steps and batch_size must be positive")
    if not 0.0 < config.training.mask_probability <= 1.0:
        raise ValueError("mask_probability must be in (0, 1]")
    if not 0.0 <= config.training.synthetic_probability <= 1.0:
        raise ValueError("synthetic_probability must be in [0, 1]")
    if config.training.checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be positive")
    if config.training.fitness_aggregation not in {
        "observation",
        "minimum-by-action",
    }:
        raise ValueError(
            "training.fitness_aggregation must be observation or minimum-by-action"
        )
    if any(
        weight < 0
        for weight in (
            config.objective.metric_weight,
            config.objective.masked_weight,
            config.objective.ranking_weight,
            config.objective.preference_weight,
        )
    ):
        raise ValueError("objective weights cannot be negative")
    if config.objective.ranking_margin < 0 or config.objective.preference_margin < 0:
        raise ValueError("objective margins cannot be negative")
    if config.objective.preference_temperature <= 0:
        raise ValueError("objective.preference_temperature must be positive")

    base = config_path.parent
    paths: dict[str, Path] = {}
    for name in ("dataset_path", "manifest_path", "run_dir"):
        value = data[name]
        if not isinstance(value, str) or not value:
            raise ValueError(f"data.{name} must be a non-empty path string")
        path = Path(value)
        paths[name] = path if path.is_absolute() else (base / path).resolve()
    return config, paths


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _config_hash(config: ExperimentConfig) -> str:
    return _hash_bytes(_canonical_json(asdict(config)).encode("utf-8"))


def _transform_metric(field: str, value: float) -> float:
    if field in {"artifact_bytes", "kl_divergence", "tok_per_s"}:
        if value < 0:
            raise ValueError(f"{field} cannot be negative")
        return math.log1p(value)
    return value


def _load_data(
    dataset_path: Path,
    manifest_path: Path,
    *,
    fitness_aggregation: str = "observation",
) -> tuple[_PreparedData, str]:
    dataset_payload = Path(dataset_path).read_bytes()
    dataset_sha256 = _hash_bytes(dataset_payload)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("dataset_sha256") != dataset_sha256:
        raise ValueError("dataset hash does not match its manifest")
    rows = tuple(
        json.loads(line)
        for line in dataset_payload.decode("utf-8").splitlines()
        if line.strip()
    )
    if not rows:
        raise ValueError("trajectory dataset is empty")
    if int(manifest.get("records", -1)) != len(rows):
        raise ValueError("dataset record count does not match its manifest")

    splits: dict[str, list[int]] = {"train": [], "validation": [], "test": []}
    action_names: set[str] = set()
    max_nodes = 0
    for index, row in enumerate(rows):
        split = row.get("split")
        if split not in splits:
            raise ValueError(f"row {index} has invalid split {split!r}")
        tokens = row.get("action_tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError(f"row {index} has no action tokens")
        if not all(isinstance(token, str) and token for token in tokens):
            raise ValueError(f"row {index} has an invalid action token")
        splits[split].append(index)
        action_names.update(tokens)
        max_nodes = max(max_nodes, len(tokens))
    if any(not indices for indices in splits.values()):
        raise ValueError("train, validation, and test splits must all be non-empty")

    vocab = {PAD_TOKEN: 0, MASK_TOKEN: 1}
    vocab.update({token: index + 2 for index, token in enumerate(sorted(action_names))})
    actions = torch.zeros((len(rows), max_nodes), dtype=torch.long)
    raw_targets = torch.zeros((len(rows), len(METRIC_FIELDS)), dtype=torch.float32)
    metric_mask = torch.zeros_like(raw_targets, dtype=torch.bool)
    for row_index, row in enumerate(rows):
        tokens = row["action_tokens"]
        actions[row_index, : len(tokens)] = torch.tensor(
            [vocab[token] for token in tokens], dtype=torch.long
        )
        outcome = row.get("outcome")
        label_mask = row.get("label_mask")
        if not isinstance(outcome, Mapping) or not isinstance(label_mask, Mapping):
            raise ValueError(f"row {row_index} is missing outcomes or label mask")
        for metric_index, field in enumerate(METRIC_FIELDS):
            present = label_mask.get(field) is True
            value = outcome.get(field)
            if not present:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"row {row_index} has invalid {field}")
            transformed = _transform_metric(field, float(value))
            if not math.isfinite(transformed):
                raise ValueError(f"row {row_index} has non-finite {field}")
            raw_targets[row_index, metric_index] = transformed
            metric_mask[row_index, metric_index] = True

    if fitness_aggregation not in {"observation", "minimum-by-action"}:
        raise ValueError("fitness_aggregation must be observation or minimum-by-action")
    fitness_index = METRIC_FIELDS.index("fitness")
    if fitness_aggregation == "minimum-by-action":
        minima: dict[tuple[str, ...], float] = {}
        for index in splits["train"]:
            if not metric_mask[index, fitness_index]:
                continue
            key = tuple(str(token) for token in rows[index]["action_tokens"])
            value = float(raw_targets[index, fitness_index])
            minima[key] = min(minima.get(key, value), value)
        for index in splits["train"]:
            if not metric_mask[index, fitness_index]:
                continue
            key = tuple(str(token) for token in rows[index]["action_tokens"])
            raw_targets[index, fitness_index] = minima[key]

    train_indices = torch.tensor(splits["train"], dtype=torch.long)
    means = torch.zeros(len(METRIC_FIELDS), dtype=torch.float32)
    scales = torch.ones(len(METRIC_FIELDS), dtype=torch.float32)
    for metric_index in range(len(METRIC_FIELDS)):
        known = metric_mask[train_indices, metric_index]
        values = raw_targets[train_indices, metric_index][known]
        if not len(values):
            continue
        means[metric_index] = values.mean()
        scale = values.std(unbiased=False)
        scales[metric_index] = scale if scale > 1e-6 else 1.0
    targets = (raw_targets - means) / scales
    targets = torch.where(metric_mask, targets, torch.zeros_like(targets))
    fitness = raw_targets[:, fitness_index]
    fitness_mask = metric_mask[:, fitness_index]
    return (
        _PreparedData(
            rows=rows,
            by_split={name: tuple(indices) for name, indices in splits.items()},
            vocab=vocab,
            actions=actions,
            metric_targets=targets,
            metric_mask=metric_mask,
            fitness=fitness,
            fitness_mask=fitness_mask,
            means=means,
            scales=scales,
            max_nodes=max_nodes,
        ),
        dataset_sha256,
    )


def _sample_batch(
    data: _PreparedData,
    *,
    batch_size: int,
    mask_probability: float,
    synthetic_probability: float,
    generator: torch.Generator,
    device: torch.device,
) -> MultiTaskBatch:
    train_indices = torch.tensor(data.by_split["train"], dtype=torch.long)
    sampled = torch.randint(
        len(train_indices), (batch_size,), generator=generator, dtype=torch.long
    )
    indices = train_indices[sampled]
    original = data.actions[indices].clone()
    metric_targets = data.metric_targets[indices].clone()
    metric_mask = data.metric_mask[indices].clone()
    fitness = data.fitness[indices].clone()
    fitness_mask = data.fitness_mask[indices].clone()
    synthetic_rows = torch.rand((batch_size,), generator=generator) < synthetic_probability
    for row in synthetic_rows.nonzero(as_tuple=False).flatten().tolist():
        positions = original[row].ne(0).nonzero(as_tuple=False).flatten()
        original[row, positions] = torch.randint(
            2,
            len(data.vocab),
            (len(positions),),
            generator=generator,
            dtype=torch.long,
        )
        metric_targets[row].zero_()
        metric_mask[row].zero_()
        fitness[row] = 0.0
        fitness_mask[row] = False
    action_ids = original.clone()
    real_tokens = original.ne(0)
    selected = torch.rand(original.shape, generator=generator) < mask_probability
    selected &= real_tokens
    for row in range(batch_size):
        if not selected[row].any():
            positions = real_tokens[row].nonzero(as_tuple=False).flatten()
            choice = torch.randint(len(positions), (1,), generator=generator).item()
            selected[row, positions[choice]] = True
    targets = torch.full_like(original, -100)
    targets[selected] = original[selected]
    action_ids[selected] = data.vocab[MASK_TOKEN]
    return MultiTaskBatch(
        action_ids=action_ids.to(device),
        masked_action_targets=targets.to(device),
        metric_targets=metric_targets.to(device),
        metric_mask=metric_mask.to(device),
        fitness=fitness.to(device),
        fitness_mask=fitness_mask.to(device),
    )


def _rank(values: Sequence[float]) -> list[float]:
    result = [0.0] * len(values)
    ordered = sorted(range(len(values)), key=lambda index: (values[index], index))
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        average = (start + end - 1) / 2.0
        for position in range(start, end):
            result[ordered[position]] = average
        start = end
    return result


def _correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 2:
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_norm = sum((a - left_mean) ** 2 for a in left)
    right_norm = sum((b - right_mean) ** 2 for b in right)
    denominator = math.sqrt(left_norm * right_norm)
    return numerator / denominator if denominator else None


def _evaluate_split(
    model: MetaOptimizerModel,
    data: _PreparedData,
    *,
    split: str,
    device: torch.device,
    seed: int,
) -> dict[str, object]:
    indices = list(data.by_split[split])
    model.eval()
    with torch.no_grad():
        output = model(data.actions[indices].to(device))
        predicted = (
            output.metrics[:, METRIC_FIELDS.index("fitness")]
            .detach()
            .float()
            .cpu()
            .tolist()
        )
    usable = [position for position, index in enumerate(indices) if data.fitness_mask[index]]
    if not usable:
        return {"records": len(indices), "labeled": 0}
    predictions = [predicted[position] for position in usable]
    actual = [float(data.fitness[indices[position]]) for position in usable]
    pair_total = 0
    pair_correct = 0
    for left in range(len(actual)):
        for right in range(left + 1, len(actual)):
            if actual[left] == actual[right]:
                continue
            pair_total += 1
            pair_correct += (predictions[left] - predictions[right]) * (
                actual[left] - actual[right]
            ) > 0
    learned_position = max(range(len(actual)), key=lambda position: predictions[position])
    oracle_position = max(range(len(actual)), key=lambda position: actual[position])
    random_position = random.Random(f"{seed}:{split}").randrange(len(actual))
    llm_positions = [
        position
        for position, original_position in enumerate(usable)
        if data.rows[indices[original_position]].get("lineage", {}).get("arm")
        == "local-llm"
    ]
    llm_fitness = max((actual[position] for position in llm_positions), default=None)
    learned_fitness = actual[learned_position]
    return {
        "records": len(indices),
        "labeled": len(actual),
        "spearman": _correlation(_rank(predictions), _rank(actual)),
        "pairwise_accuracy": pair_correct / pair_total if pair_total else None,
        "selected_fitness": learned_fitness,
        "oracle_fitness": actual[oracle_position],
        "selection_regret": actual[oracle_position] - learned_fitness,
        "random_fitness": actual[random_position],
        "local_llm_fitness": llm_fitness,
        "beats_random": learned_fitness > actual[random_position],
        "beats_local_llm": learned_fitness > llm_fitness if llm_fitness is not None else None,
    }


def _update_hash(hasher: "hashlib._Hash", value: object) -> None:
    if isinstance(value, Tensor):
        tensor = value.detach().cpu().contiguous()
        hasher.update(str(tensor.dtype).encode())
        hasher.update(_canonical_json(list(tensor.shape)).encode())
        hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, Mapping):
        for key in sorted(value, key=str):
            hasher.update(str(key).encode())
            _update_hash(hasher, value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            _update_hash(hasher, item)
    else:
        hasher.update(repr(value).encode())


def _object_hash(value: object) -> str:
    hasher = hashlib.sha256()
    _update_hash(hasher, value)
    return hasher.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _save_checkpoint(run_dir: Path, payload: Mapping[str, object]) -> dict[str, object]:
    step = int(payload["global_step"])
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"step-{step:08d}.pt"
    temporary = checkpoint.with_name(f".{checkpoint.name}.tmp")
    with temporary.open("wb") as handle:
        torch.save(dict(payload), handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, checkpoint)
    checkpoint_sha256 = _hash_bytes(checkpoint.read_bytes())
    latest = {
        "schema_version": 1,
        "latest_step": step,
        "checkpoint": checkpoint.relative_to(run_dir).as_posix(),
        "checkpoint_sha256": checkpoint_sha256,
    }
    _atomic_json(run_dir / "latest.json", latest)
    return latest


def _load_checkpoint(run_dir: Path) -> tuple[dict[str, object], dict[str, object]]:
    latest_path = run_dir / "latest.json"
    if not latest_path.is_file():
        raise ValueError("resume requested but latest.json is missing")
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    checkpoint = run_dir / str(latest.get("checkpoint") or "")
    if not checkpoint.is_file():
        raise ValueError("resume checkpoint is missing")
    if _hash_bytes(checkpoint.read_bytes()) != latest.get("checkpoint_sha256"):
        raise ValueError("resume checkpoint hash mismatch")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("resume checkpoint payload is invalid")
    return latest, payload


def _learning_rate_lambda(step: int, *, warmup: int, total: int) -> float:
    if warmup and step < warmup:
        return max(1e-8, (step + 1) / warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train_experiment(
    *,
    config: ExperimentConfig,
    dataset_path: Path,
    manifest_path: Path,
    run_dir: Path,
    resume: bool = False,
    stop_after: int | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    data, dataset_sha256 = _load_data(
        dataset_path,
        manifest_path,
        fitness_aggregation=config.training.fitness_aggregation,
    )
    real_evaluation_ids: set[str] = set()
    for index, row in enumerate(data.rows):
        if not data.fitness_mask[index]:
            continue
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            if config.objective.preference_weight > 0:
                raise ValueError(
                    "preference training requires a stable example_id for every real evaluation"
                )
            continue
        real_evaluation_ids.add(example_id)
    if (
        config.objective.preference_weight > 0
        and len(real_evaluation_ids) < MINIMUM_PREFERENCE_RECORDS
    ):
        raise ValueError(
            "preference training requires at least 250 unique real evaluations; "
            f"found {len(real_evaluation_ids)}"
        )
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    target_step = config.training.total_steps if stop_after is None else stop_after
    if target_step < 1 or target_step > config.training.total_steps:
        raise ValueError("stop_after must be within the configured total_steps")
    config_sha256 = _config_hash(config)

    device = torch.device(config.training.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA training requested but CUDA is unavailable")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if config.training.dtype not in {"float32", "bfloat16", "float16"}:
        raise ValueError("dtype must be float32, bfloat16, or float16")
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.training.seed)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.training.seed + 1)

    model = MetaOptimizerModel(
        vocab_size=len(data.vocab),
        max_nodes=data.max_nodes,
        metric_count=len(METRIC_FIELDS),
        **asdict(config.model),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _learning_rate_lambda(
            step,
            warmup=config.training.warmup_steps,
            total=config.training.total_steps,
        ),
    )
    start_step = 0
    resume_count = 0
    loss_history: list[dict[str, float | int]] = []
    if resume:
        _, checkpoint = _load_checkpoint(run_dir)
        if checkpoint.get("dataset_sha256") != dataset_sha256:
            raise ValueError("resume dataset hash mismatch")
        if checkpoint.get("config_sha256") != config_sha256:
            raise ValueError("resume config hash mismatch")
        if checkpoint.get("vocab") != dict(data.vocab):
            raise ValueError("resume vocabulary mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        generator.set_state(checkpoint["sample_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        cuda_rng = checkpoint.get("cuda_rng")
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)
        start_step = int(checkpoint["global_step"])
        resume_count = int(checkpoint.get("resume_count", 0)) + 1
        loss_history = list(checkpoint.get("loss_history", []))
    if start_step > target_step:
        raise ValueError("checkpoint step is beyond requested stop_after")

    autocast_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }.get(config.training.dtype)
    for step in range(start_step, target_step):
        model.train()
        batch = _sample_batch(
            data,
            batch_size=config.training.batch_size,
            mask_probability=config.training.mask_probability,
            synthetic_probability=config.training.synthetic_probability,
            generator=generator,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type=device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else nullcontext()
        )
        with context:
            output = model(batch.action_ids)
            losses = compute_multitask_loss(
                output,
                batch,
                **asdict(config.objective),
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        global_step = step + 1
        loss_history.append(
            {
                "step": global_step,
                **{name: float(value.detach().float().cpu()) for name, value in losses.items()},
            }
        )
        if (
            global_step % config.training.checkpoint_interval == 0
            or global_step == target_step
        ):
            checkpoint_payload: dict[str, object] = {
                "schema_version": 1,
                "global_step": global_step,
                "resume_count": resume_count,
                "config_sha256": config_sha256,
                "dataset_sha256": dataset_sha256,
                "vocab": dict(data.vocab),
                "normalization": {
                    "fields": METRIC_FIELDS,
                    "means": data.means,
                    "scales": data.scales,
                },
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "sample_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
                "loss_history": loss_history,
            }
            latest = _save_checkpoint(run_dir, checkpoint_payload)

    report: dict[str, object] = {
        "schema_version": 1,
        "status": "complete" if target_step == config.training.total_steps else "interrupted",
        "arm": config.training.arm,
        "global_step": target_step,
        "resume_count": resume_count,
        "config": asdict(config),
        "config_sha256": config_sha256,
        "dataset_path": Path(dataset_path).as_posix(),
        "dataset_sha256": dataset_sha256,
        "dataset_records": len(data.rows),
        "preference_gate": {
            "enabled": config.objective.preference_weight > 0,
            "minimum_unique_real_evaluations": MINIMUM_PREFERENCE_RECORDS,
            "unique_real_evaluations": len(real_evaluation_ids),
        },
        "vocab": dict(data.vocab),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": str(device),
        "wall_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "model_tensor_sha256": _object_hash(model.state_dict()),
        "optimizer_tensor_sha256": _object_hash(optimizer.state_dict()),
        "last_losses": loss_history[-1] if loss_history else None,
        "evaluation": {
            split: _evaluate_split(
                model,
                data,
                split=split,
                device=device,
                seed=config.training.seed,
            )
            for split in ("validation", "test")
        },
        "checkpoint": latest,
    }
    _atomic_json(run_dir / "report.json", report)
    return report
