"""Evolutionary search driver: frontier-seeded mutation over layer schedules.

Population = Pareto-frontier records whose configs are pure layer schedules.
Proposals mix one-step perturbs, double perturbs, and crossover, deduped
against the whole experiment memory so no recipe is ever re-measured.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable

from squeeze.candidates.layer_schedule import (
    BASE_LADDER_TYPE,
    LayerSchedule,
    crossover,
    perturb,
)
from squeeze.candidates.schema import CandidateConfig
from squeeze.candidates.store import ExperimentStore

_BLK_PATTERN = re.compile(r"^blk\.(\d+)\.([a-z_]+)$")


def schedule_from_candidate(
    config: CandidateConfig, block_count: int
) -> LayerSchedule | None:
    """Inverse of LayerSchedule.to_candidate; None if not purely expressible."""
    if config.quantization.default_type not in BASE_LADDER_TYPE:
        return None
    overrides = []
    for pattern, qtype in config.quantization.per_tensor_overrides:
        match = _BLK_PATTERN.match(pattern)
        if match is None:
            return None
        overrides.append((int(match.group(1)), match.group(2), qtype))
    schedule = LayerSchedule(
        base_type=config.quantization.default_type,
        block_count=block_count,
        overrides=tuple(sorted(overrides)),
        use_imatrix=config.quantization.use_imatrix,
    )
    return schedule if not schedule.validate() else None


def frontier_population(
    store: ExperimentStore,
    block_count: int,
    objectives: tuple[str, ...] = ("quality_loss", "model_size_mb"),
) -> list[LayerSchedule]:
    population = []
    for record in store.pareto_frontier(objectives):
        schedule = schedule_from_candidate(record.config, block_count)
        if schedule is not None:
            population.append(schedule)
    return population


def propose(
    population: list[LayerSchedule],
    store: ExperimentStore,
    source_model: str,
    rng: random.Random,
    count: int,
    max_attempts: int = 200,
) -> list[CandidateConfig]:
    """Generate up to `count` unseen candidates from the population."""
    if not population:
        raise ValueError("empty population: measure some layer schedules first")
    proposals: list[CandidateConfig] = []
    seen_hashes: set[str] = set()
    attempts = 0
    while len(proposals) < count and attempts < max_attempts:
        attempts += 1
        roll = rng.random()
        parent = rng.choice(population)
        if roll < 0.5:
            child = perturb(parent, rng)
        elif roll < 0.75:
            child = perturb(perturb(parent, rng), rng)
        else:
            mates = [
                s for s in population
                if s is not parent
                and s.block_count == parent.block_count
                and s.base_type == parent.base_type
                and s.use_imatrix == parent.use_imatrix
            ]
            if not mates:
                child = perturb(parent, rng)
            else:
                child = crossover(parent, rng.choice(mates), rng)
        if child.validate():
            continue
        config = child.to_candidate(source_model)
        digest = config.content_hash()
        if digest in seen_hashes or store.seen(config):
            continue
        seen_hashes.add(digest)
        proposals.append(config)
    return proposals
