from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Mapping, Protocol, Sequence

import numpy as np
import sklearn
import torch
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder

from squeeze.genome import Schedule
from squeeze.meta_optimizer.model import MetaOptimizerModel
from squeeze.meta_optimizer.training import (
    METRIC_FIELDS,
    _load_checkpoint,
    _load_data,
    _object_hash,
)
from squeeze.search.tier1 import (
    SUPPORTED_SPECS,
    build_schedule,
    pythia_weight_layout,
    schedule_assignments,
)


class ScheduleScorer(Protocol):
    def score_many(
        self, action_tokens: Sequence[tuple[str, ...]]
    ) -> tuple[tuple[float, float], ...]: ...


def validation_ensemble_weights(
    reports: Sequence[Mapping[str, object]],
    *,
    temperature: float = 0.25,
) -> tuple[float, ...]:
    if not reports:
        raise ValueError("validation weighting requires at least one report")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("validation weighting temperature must be positive")
    scores: list[float] = []
    for report in reports:
        evaluation = report.get("evaluation")
        validation = evaluation.get("validation") if isinstance(evaluation, Mapping) else None
        if not isinstance(validation, Mapping):
            raise ValueError("ensemble report is missing validation metrics")
        pairwise = float(validation.get("pairwise_accuracy", math.nan))
        spearman = float(validation.get("spearman", math.nan))
        if (
            not math.isfinite(pairwise)
            or not 0.0 <= pairwise <= 1.0
            or not math.isfinite(spearman)
            or not -1.0 <= spearman <= 1.0
        ):
            raise ValueError("ensemble validation metrics are invalid")
        # Both terms map to [0, 1]. Test metrics are deliberately never read.
        scores.append(0.5 * pairwise + 0.25 * (spearman + 1.0))
    maximum = max(scores)
    unnormalized = [math.exp((score - maximum) / temperature) for score in scores]
    total = sum(unnormalized)
    return tuple(value / total for value in unnormalized)


def schedule_action_tokens(schedule: Schedule) -> tuple[str, ...]:
    assignments = schedule_assignments(schedule)
    return tuple(assignments[path].label for path in sorted(pythia_weight_layout()))


def enumerate_single_target_mutations(schedule: Schedule) -> tuple[Schedule, ...]:
    assignments = schedule_assignments(schedule)
    candidates: list[Schedule] = []
    for path in sorted(pythia_weight_layout()):
        current = assignments[path]
        for spec in SUPPORTED_SPECS:
            if spec == current:
                continue
            mutated = dict(assignments)
            mutated[path] = spec
            candidates.append(build_schedule(mutated))
    return tuple(sorted(candidates, key=lambda candidate: candidate.fingerprint()))


class LearnedScheduleProposer:
    model_id = "squeeze-learned-meta-optimizer"

    def __init__(self, scorer: ScheduleScorer, *, uncertainty_weight: float = 0.0) -> None:
        if uncertainty_weight < 0:
            raise ValueError("uncertainty_weight cannot be negative")
        self.scorer = scorer
        self.uncertainty_weight = uncertainty_weight

    def propose(self, schedule: Schedule, **_: object) -> Schedule:
        candidates = enumerate_single_target_mutations(schedule)
        scored = self.scorer.score_many(
            tuple(schedule_action_tokens(candidate) for candidate in candidates)
        )
        if len(scored) != len(candidates):
            raise ValueError("learned scorer returned the wrong number of scores")
        best_index = max(
            range(len(candidates)),
            key=lambda index: scored[index][0]
            + self.uncertainty_weight * scored[index][1],
        )
        return candidates[best_index]


class CheckpointEnsemble:
    """Rehash and load multiple trained replicas for mean/uncertainty scoring."""

    def __init__(
        self,
        *,
        run_dirs: Sequence[Path],
        dataset_path: Path,
        manifest_path: Path,
        device: str = "cpu",
        weighting: str = "uniform",
        validation_temperature: float = 0.25,
    ) -> None:
        if not run_dirs:
            raise ValueError("at least one ensemble run is required")
        self.device = torch.device(device)
        self.data, dataset_sha256 = _load_data(dataset_path, manifest_path)
        self.models: list[MetaOptimizerModel] = []
        reports: list[Mapping[str, object]] = []
        for run_dir_value in run_dirs:
            run_dir = Path(run_dir_value)
            report_path = run_dir / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            reports.append(report)
            if report.get("status") != "complete":
                raise ValueError(f"ensemble member is incomplete: {run_dir}")
            if report.get("dataset_sha256") != dataset_sha256:
                raise ValueError(f"ensemble member dataset mismatch: {run_dir}")
            _, checkpoint = _load_checkpoint(run_dir)
            model_config = report.get("config", {}).get("model")
            if not isinstance(model_config, dict):
                raise ValueError(f"ensemble member has no model config: {run_dir}")
            model = MetaOptimizerModel(
                vocab_size=len(self.data.vocab),
                max_nodes=self.data.max_nodes,
                metric_count=len(METRIC_FIELDS),
                **model_config,
            ).to(self.device)
            model.load_state_dict(checkpoint["model"])
            model.eval()
            if _object_hash(model.state_dict()) != report.get("model_tensor_sha256"):
                raise ValueError(f"ensemble member tensor hash mismatch: {run_dir}")
            self.models.append(model)
        if weighting == "uniform":
            self.member_weights = tuple(1.0 / len(self.models) for _ in self.models)
        elif weighting == "validation-softmax":
            self.member_weights = validation_ensemble_weights(
                reports,
                temperature=validation_temperature,
            )
        else:
            raise ValueError(f"unknown ensemble weighting: {weighting}")
        self.weighting = weighting

    def score_many(
        self, action_tokens: Sequence[tuple[str, ...]]
    ) -> tuple[tuple[float, float], ...]:
        if not action_tokens:
            return ()
        actions = torch.zeros(
            (len(action_tokens), self.data.max_nodes), dtype=torch.long, device=self.device
        )
        for row, tokens in enumerate(action_tokens):
            if len(tokens) > self.data.max_nodes:
                raise ValueError("candidate exceeds the trained node count")
            try:
                ids = [self.data.vocab[token] for token in tokens]
            except KeyError as exc:
                raise ValueError(f"candidate contains unseen action {exc.args[0]!r}") from exc
            actions[row, : len(ids)] = torch.tensor(ids, device=self.device)
        predictions = []
        fitness_index = METRIC_FIELDS.index("fitness")
        with torch.no_grad():
            for model in self.models:
                predictions.append(model(actions).metrics[:, fitness_index].float())
        stacked = torch.stack(predictions)
        weights = torch.tensor(
            self.member_weights,
            dtype=stacked.dtype,
            device=stacked.device,
        ).unsqueeze(1)
        means = (stacked * weights).sum(dim=0)
        variance = (weights * (stacked - means.unsqueeze(0)).square()).sum(dim=0)
        uncertainty = variance.clamp_min(0.0).sqrt()
        return tuple(
            (float(means[index].cpu()), float(uncertainty[index].cpu()))
            for index in range(len(action_tokens))
        )


class ClassicalScheduleEnsemble:
    """Deterministic standardized ensemble for small tabular schedule datasets."""

    KIND = "classical-standardized-ensemble-v1"
    RIDGE_ALPHAS = tuple(float(value) for value in np.logspace(-3, 3, 13))

    def __init__(
        self,
        *,
        dataset_path: Path,
        manifest_path: Path,
        seed: int = 1745,
        tree_count: int = 800,
    ) -> None:
        if tree_count < 1:
            raise ValueError("classical tree_count must be positive")
        self.seed = int(seed)
        self.tree_count = int(tree_count)
        self.data, self.dataset_sha256 = _load_data(
            dataset_path,
            manifest_path,
            fitness_aggregation="minimum-by-action",
        )
        grouped: dict[tuple[str, ...], float] = {}
        for index in self.data.by_split["train"]:
            if not self.data.fitness_mask[index]:
                continue
            tokens = tuple(str(token) for token in self.data.rows[index]["action_tokens"])
            value = float(self.data.fitness[index])
            grouped[tokens] = min(grouped.get(tokens, value), value)
        if len(grouped) < 10:
            raise ValueError("classical scorer requires at least 10 unique training actions")

        training_tokens = tuple(sorted(grouped))
        training_actions = self._encode(training_tokens)
        targets = np.asarray([grouped[tokens] for tokens in training_tokens], dtype=np.float64)
        positive = targets > 0.0
        if int(positive.sum()) < 5:
            raise ValueError("classical scorer requires at least 5 positive training actions")

        categories = [np.arange(len(self.data.vocab), dtype=np.int64)] * self.data.max_nodes
        self.one_hot = OneHotEncoder(
            categories=categories,
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        )
        one_hot_actions = self.one_hot.fit_transform(training_actions)
        self.ridge = RidgeCV(alphas=self.RIDGE_ALPHAS, cv=5).fit(
            one_hot_actions[positive],
            targets[positive],
        )
        self.random_forest = RandomForestRegressor(
            n_estimators=self.tree_count,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=self.seed,
            n_jobs=-1,
        ).fit(training_actions, targets)
        self.extra_trees = ExtraTreesRegressor(
            n_estimators=self.tree_count,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=self.seed,
            n_jobs=-1,
        ).fit(training_actions, targets)
        self.models = (
            ("positive-ridgecv", self.ridge, "one-hot"),
            ("random-forest", self.random_forest, "ordinal"),
            ("extra-trees", self.extra_trees, "ordinal"),
        )
        self.calibration: tuple[tuple[float, float], ...] = tuple(
            self._calibration(model, representation, training_actions, one_hot_actions)
            for _, model, representation in self.models
        )
        self.training_rows = len(self.data.by_split["train"])
        self.unique_training_actions = len(grouped)
        self.positive_training_actions = int(positive.sum())
        self.member_weights = tuple(1.0 / len(self.models) for _ in self.models)

    def _encode(self, action_tokens: Sequence[tuple[str, ...]]) -> np.ndarray:
        actions = np.zeros((len(action_tokens), self.data.max_nodes), dtype=np.int64)
        for row, tokens in enumerate(action_tokens):
            if len(tokens) > self.data.max_nodes:
                raise ValueError("candidate exceeds the trained node count")
            try:
                actions[row, : len(tokens)] = [self.data.vocab[token] for token in tokens]
            except KeyError as exc:
                raise ValueError(f"candidate contains unseen action {exc.args[0]!r}") from exc
        return actions

    @staticmethod
    def _calibration(
        model: object,
        representation: str,
        ordinal_actions: np.ndarray,
        one_hot_actions: np.ndarray,
    ) -> tuple[float, float]:
        inputs = one_hot_actions if representation == "one-hot" else ordinal_actions
        predictions = np.asarray(model.predict(inputs), dtype=np.float64)
        mean = float(predictions.mean())
        scale = float(predictions.std())
        return mean, scale if scale > 1e-8 else 1.0

    def score_many(
        self, action_tokens: Sequence[tuple[str, ...]]
    ) -> tuple[tuple[float, float], ...]:
        if not action_tokens:
            return ()
        ordinal_actions = self._encode(action_tokens)
        one_hot_actions = self.one_hot.transform(ordinal_actions)
        standardized: list[np.ndarray] = []
        for (_, model, representation), (mean, scale) in zip(
            self.models, self.calibration, strict=True
        ):
            inputs = one_hot_actions if representation == "one-hot" else ordinal_actions
            predictions = np.asarray(model.predict(inputs), dtype=np.float64)
            standardized.append((predictions - mean) / scale)
        stacked = np.stack(standardized)
        means = stacked.mean(axis=0)
        uncertainty = stacked.std(axis=0)
        return tuple(
            (float(means[index]), float(uncertainty[index]))
            for index in range(len(action_tokens))
        )

    def descriptor(self) -> dict[str, object]:
        members = []
        for (name, _, representation), (mean, scale), weight in zip(
            self.models, self.calibration, self.member_weights, strict=True
        ):
            member: dict[str, object] = {
                "name": name,
                "representation": representation,
                "calibration_mean": mean,
                "calibration_scale": scale,
                "weight": weight,
            }
            if name == "positive-ridgecv":
                member["selected_alpha"] = float(self.ridge.alpha_)
                member["candidate_alphas"] = list(self.RIDGE_ALPHAS)
            else:
                member["tree_count"] = self.tree_count
                member["min_samples_leaf"] = 2
                member["max_features"] = 0.7 if name == "random-forest" else 1.0
            members.append(member)
        return {
            "kind": self.KIND,
            "seed": self.seed,
            "tree_count": self.tree_count,
            "dataset_sha256": self.dataset_sha256,
            "fitness_aggregation": "minimum-by-action",
            "training_rows": self.training_rows,
            "unique_training_actions": self.unique_training_actions,
            "positive_training_actions": self.positive_training_actions,
            "packages": {
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "members": members,
        }


def select_active_candidates(
    *,
    parents: Sequence[Schedule],
    scorer: ScheduleScorer,
    existing_fingerprints: set[str],
    learned_budget: int,
    random_budget: int,
    seed: int,
    exploit_count: int | None = None,
    uncertainty_count: int | None = None,
) -> dict[str, tuple[dict[str, object], ...]]:
    if not parents:
        raise ValueError("active selection requires at least one parent")
    if learned_budget < 1 or random_budget < 1:
        raise ValueError("active selection budgets must be positive")
    pool_by_fingerprint: dict[str, tuple[Schedule, str]] = {}
    for parent in parents:
        for candidate in enumerate_single_target_mutations(parent):
            fingerprint = candidate.fingerprint()
            if fingerprint in existing_fingerprints:
                continue
            pool_by_fingerprint.setdefault(fingerprint, (candidate, parent.fingerprint()))
    pool = [pool_by_fingerprint[key] for key in sorted(pool_by_fingerprint)]
    if len(pool) < learned_budget + random_budget:
        raise ValueError("active candidate pool is smaller than the requested budgets")
    scores = scorer.score_many(
        tuple(schedule_action_tokens(candidate) for candidate, _ in pool)
    )
    if len(scores) != len(pool):
        raise ValueError("active scorer returned the wrong number of scores")

    remaining = set(range(len(pool)))
    resolved_exploit_count = (
        max(1, round(learned_budget * 0.5))
        if exploit_count is None
        else exploit_count
    )
    resolved_uncertainty_count = (
        max(0, round(learned_budget * 0.25))
        if uncertainty_count is None
        else uncertainty_count
    )
    if resolved_exploit_count < 0 or resolved_uncertainty_count < 0:
        raise ValueError("active role counts must be nonnegative")
    if resolved_exploit_count + resolved_uncertainty_count > learned_budget:
        raise ValueError("active role counts exceed the learned budget")
    novelty_count = learned_budget - resolved_exploit_count - resolved_uncertainty_count
    chosen: list[tuple[int, str]] = []
    exploit = sorted(remaining, key=lambda index: (scores[index][0], -index), reverse=True)[
        :resolved_exploit_count
    ]
    for index in exploit:
        remaining.remove(index)
        chosen.append((index, "exploit"))
    uncertain = sorted(
        remaining, key=lambda index: (scores[index][1], -index), reverse=True
    )[:resolved_uncertainty_count]
    for index in uncertain:
        remaining.remove(index)
        chosen.append((index, "uncertainty"))
    rng = random.Random(seed)
    novelty = rng.sample(sorted(remaining), novelty_count)
    for index in novelty:
        remaining.remove(index)
        chosen.append((index, "novelty"))
    matched_random = rng.sample(sorted(remaining), random_budget)

    def item(index: int, role: str) -> dict[str, object]:
        candidate, parent_fingerprint = pool[index]
        mean, uncertainty = scores[index]
        return {
            "schedule": candidate,
            "parent_fingerprint": parent_fingerprint,
            "selection_role": role,
            "predicted_fitness": mean,
            "predicted_uncertainty": uncertainty,
        }

    return {
        "learned": tuple(item(index, role) for index, role in chosen),
        "random": tuple(item(index, "matched-random") for index in matched_random),
    }
