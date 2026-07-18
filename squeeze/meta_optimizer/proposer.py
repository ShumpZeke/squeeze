from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Protocol, Sequence

import torch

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
    ) -> None:
        if not run_dirs:
            raise ValueError("at least one ensemble run is required")
        self.device = torch.device(device)
        self.data, dataset_sha256 = _load_data(dataset_path, manifest_path)
        self.models: list[MetaOptimizerModel] = []
        for run_dir_value in run_dirs:
            run_dir = Path(run_dir_value)
            report_path = run_dir / "report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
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
        means = stacked.mean(dim=0)
        uncertainty = stacked.std(dim=0, unbiased=False)
        return tuple(
            (float(means[index].cpu()), float(uncertainty[index].cpu()))
            for index in range(len(action_tokens))
        )


def select_active_candidates(
    *,
    parents: Sequence[Schedule],
    scorer: ScheduleScorer,
    existing_fingerprints: set[str],
    learned_budget: int,
    random_budget: int,
    seed: int,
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
    exploit_count = max(1, round(learned_budget * 0.5))
    uncertainty_count = max(0, round(learned_budget * 0.25))
    if exploit_count + uncertainty_count > learned_budget:
        uncertainty_count = learned_budget - exploit_count
    novelty_count = learned_budget - exploit_count - uncertainty_count
    chosen: list[tuple[int, str]] = []
    exploit = sorted(remaining, key=lambda index: (scores[index][0], -index), reverse=True)[
        :exploit_count
    ]
    for index in exploit:
        remaining.remove(index)
        chosen.append((index, "exploit"))
    uncertain = sorted(
        remaining, key=lambda index: (scores[index][1], -index), reverse=True
    )[:uncertainty_count]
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
