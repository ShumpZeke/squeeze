from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from pathlib import Path
from typing import Any, Callable, Protocol

from squeeze.genome import Schedule
from squeeze.search.archive import ArchiveEntry, MapElitesArchive
from squeeze.search.checkpoint import load_checkpoint, write_checkpoint_atomic
from squeeze.search.tier1 import mutate_random


@dataclass(frozen=True)
class CandidateMetrics:
    artifact_bytes: int
    kl_divergence: float
    tok_per_s: float
    fitness: float


@dataclass(frozen=True)
class EvaluatedGenome:
    schedule: Schedule
    metrics: CandidateMetrics
    arm: str
    parent_fingerprint: str | None

    @property
    def fingerprint(self) -> str:
        return self.schedule.fingerprint()


@dataclass(frozen=True)
class SearchProtocol:
    seed: int
    generations: int
    island_count: int
    elites_per_island: int
    heldout_interval: int
    evaluation_identity: str = "unspecified"
    size_reference_bytes: int = 374_998_696
    heldout_max_relative_divergence: float = 0.10
    compression_bucket_width: float = 0.1
    speed_bucket_width: float = 5.0


@dataclass(frozen=True)
class SearchResult:
    generation: int
    resume_count: int
    champion: EvaluatedGenome
    evaluated: tuple[EvaluatedGenome, ...]
    archive: MapElitesArchive
    arm_stats: dict[str, dict[str, int]]
    heldout_checks: tuple[dict[str, Any], ...]


class LocalProposer(Protocol):
    model_id: str

    def propose(self, schedule: Schedule, **context: Any) -> Schedule: ...


def _protocol_identity(protocol: SearchProtocol) -> dict[str, Any]:
    payload = asdict(protocol)
    payload.pop("generations")
    return payload


def _rng_to_json(state: tuple[Any, ...]) -> list[Any]:
    return [state[0], list(state[1]), state[2]]


def _rng_from_json(payload: list[Any]) -> tuple[Any, ...]:
    return (int(payload[0]), tuple(int(value) for value in payload[1]), payload[2])


def _evaluated_to_dict(item: EvaluatedGenome) -> dict[str, Any]:
    return {
        "schedule": item.schedule.canonical_dict(),
        "metrics": asdict(item.metrics),
        "arm": item.arm,
        "parent_fingerprint": item.parent_fingerprint,
    }


def _evaluated_from_dict(payload: dict[str, Any]) -> EvaluatedGenome:
    return EvaluatedGenome(
        schedule=Schedule.from_dict(payload["schedule"]),
        metrics=CandidateMetrics(**payload["metrics"]),
        arm=str(payload["arm"]),
        parent_fingerprint=payload.get("parent_fingerprint"),
    )


def _archive_entry(item: EvaluatedGenome, protocol: SearchProtocol) -> ArchiveEntry:
    return ArchiveEntry(
        fingerprint=item.fingerprint,
        fitness=item.metrics.fitness,
        compression_ratio=protocol.size_reference_bytes / item.metrics.artifact_bytes,
        tok_per_s=item.metrics.tok_per_s,
        payload={"arm": item.arm, "schedule_fingerprint": item.fingerprint},
    )


def _proposer_checkpoint_state(proposer: LocalProposer) -> dict[str, Any]:
    snapshot = getattr(proposer, "checkpoint_state", None)
    return snapshot() if callable(snapshot) else {}


def _checkpoint_payload(
    *,
    protocol: SearchProtocol,
    proposer: LocalProposer,
    generation: int,
    rng: random.Random,
    evaluated: dict[str, EvaluatedGenome],
    populations: list[list[str]],
    archive: MapElitesArchive,
    arm_stats: dict[str, dict[str, int]],
    heldout_checks: list[dict[str, Any]],
    resume_count: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "protocol_identity": _protocol_identity(protocol),
        "target_generations": protocol.generations,
        "proposer_model_id": proposer.model_id,
        "proposer_state": _proposer_checkpoint_state(proposer),
        "generation": generation,
        "resume_count": resume_count,
        "rng_state": _rng_to_json(rng.getstate()),
        "evaluated": {
            fingerprint: _evaluated_to_dict(evaluated[fingerprint])
            for fingerprint in sorted(evaluated)
        },
        "populations": populations,
        "archive": archive.to_dict(),
        "arm_stats": arm_stats,
        "heldout_checks": heldout_checks,
    }


def run_evolution(
    *,
    protocol: SearchProtocol,
    seeds: tuple[Schedule, ...],
    evaluate: Callable[[Schedule], CandidateMetrics],
    evaluate_heldout: Callable[[Schedule], float],
    proposer: LocalProposer,
    checkpoint_path: Path,
    resume: bool = False,
) -> SearchResult:
    if protocol.generations < 0 or protocol.island_count < 2 or protocol.elites_per_island <= 0:
        raise ValueError("Tier 1 requires nonnegative generations and at least two valid islands")
    if protocol.heldout_interval <= 0:
        raise ValueError("Tier 1 heldout interval must be positive")

    rng = random.Random(protocol.seed)
    if resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint.get("protocol_identity") != _protocol_identity(protocol):
            raise ValueError("Tier 1 checkpoint protocol identity changed")
        if checkpoint.get("proposer_model_id") != proposer.model_id:
            raise ValueError("Tier 1 checkpoint local-LLM identity changed")
        restore_proposer = getattr(proposer, "restore_checkpoint_state", None)
        if callable(restore_proposer):
            restore_proposer(checkpoint.get("proposer_state", {}))
        generation = int(checkpoint["generation"])
        rng.setstate(_rng_from_json(checkpoint["rng_state"]))
        evaluated = {
            fingerprint: _evaluated_from_dict(payload)
            for fingerprint, payload in checkpoint["evaluated"].items()
        }
        populations = [[str(item) for item in population] for population in checkpoint["populations"]]
        archive = MapElitesArchive.from_dict(checkpoint["archive"])
        arm_stats = checkpoint["arm_stats"]
        heldout_checks = checkpoint["heldout_checks"]
        resume_count = int(checkpoint.get("resume_count", 0)) + 1
    else:
        generation = 0
        evaluated: dict[str, EvaluatedGenome] = {}
        populations = [[] for _ in range(protocol.island_count)]
        archive = MapElitesArchive(
            compression_bucket_width=protocol.compression_bucket_width,
            speed_bucket_width=protocol.speed_bucket_width,
        )
        arm_stats = {
            "random": {"proposals": 0, "wins": 0},
            "local-llm": {"proposals": 0, "wins": 0},
        }
        heldout_checks: list[dict[str, Any]] = []
        resume_count = 0
        for index, schedule in enumerate(seeds):
            fingerprint = schedule.fingerprint()
            if fingerprint not in evaluated:
                item = EvaluatedGenome(schedule, evaluate(schedule), "seed", None)
                evaluated[fingerprint] = item
                archive.add(_archive_entry(item, protocol))
            populations[index % protocol.island_count].append(fingerprint)
        for index, population in enumerate(populations):
            if not population:
                best = max(evaluated.values(), key=lambda item: (item.metrics.fitness, item.fingerprint))
                populations[index] = [best.fingerprint]
        write_checkpoint_atomic(
            checkpoint_path,
            _checkpoint_payload(
                protocol=protocol,
                proposer=proposer,
                generation=0,
                rng=rng,
                evaluated=evaluated,
                populations=populations,
                archive=archive,
                arm_stats=arm_stats,
                heldout_checks=heldout_checks,
                resume_count=resume_count,
            ),
        )

    if generation > protocol.generations:
        raise ValueError("Tier 1 checkpoint is ahead of the requested generation target")
    if resume:
        write_checkpoint_atomic(
            checkpoint_path,
            _checkpoint_payload(
                protocol=protocol,
                proposer=proposer,
                generation=generation,
                rng=rng,
                evaluated=evaluated,
                populations=populations,
                archive=archive,
                arm_stats=arm_stats,
                heldout_checks=heldout_checks,
                resume_count=resume_count,
            ),
        )

    for next_generation in range(generation + 1, protocol.generations + 1):
        for island_index in range(protocol.island_count):
            parent_fingerprint = rng.choice(populations[island_index])
            parent = evaluated[parent_fingerprint]
            proposals = (
                ("random", mutate_random(parent.schedule, rng)),
                (
                    "local-llm",
                    proposer.propose(
                        parent.schedule,
                        generation=next_generation,
                        island=island_index,
                        parent_metrics=asdict(parent.metrics),
                    ),
                ),
            )
            for arm, schedule in proposals:
                arm_stats[arm]["proposals"] += 1
                fingerprint = schedule.fingerprint()
                item = evaluated.get(fingerprint)
                if item is None:
                    item = EvaluatedGenome(
                        schedule,
                        evaluate(schedule),
                        arm,
                        parent_fingerprint,
                    )
                    evaluated[fingerprint] = item
                if item.metrics.fitness > parent.metrics.fitness:
                    arm_stats[arm]["wins"] += 1
                archive.add(_archive_entry(item, protocol))
                populations[island_index].append(fingerprint)
            populations[island_index] = [
                item.fingerprint
                for item in sorted(
                    {fingerprint: evaluated[fingerprint] for fingerprint in populations[island_index]}.values(),
                    key=lambda item: (item.metrics.fitness, item.fingerprint),
                    reverse=True,
                )[: protocol.elites_per_island]
            ]

        generation = next_generation
        champion = max(evaluated.values(), key=lambda item: (item.metrics.fitness, item.fingerprint))
        if generation % protocol.heldout_interval == 0:
            heldout_kl = float(evaluate_heldout(champion.schedule))
            fitness_kl = champion.metrics.kl_divergence
            passed = heldout_kl <= fitness_kl * (
                1.0 + protocol.heldout_max_relative_divergence
            )
            heldout_checks.append(
                {
                    "generation": generation,
                    "fitness_probe_kl": fitness_kl,
                    "heldout_probe_kl": heldout_kl,
                    "passed": passed,
                }
            )
            if not passed:
                write_checkpoint_atomic(
                    checkpoint_path,
                    _checkpoint_payload(
                        protocol=protocol,
                        proposer=proposer,
                        generation=generation,
                        rng=rng,
                        evaluated=evaluated,
                        populations=populations,
                        archive=archive,
                        arm_stats=arm_stats,
                        heldout_checks=heldout_checks,
                        resume_count=resume_count,
                    ),
                )
                raise RuntimeError("Tier 1 heldout quality diverged; search is frozen")
        write_checkpoint_atomic(
            checkpoint_path,
            _checkpoint_payload(
                protocol=protocol,
                proposer=proposer,
                generation=generation,
                rng=rng,
                evaluated=evaluated,
                populations=populations,
                archive=archive,
                arm_stats=arm_stats,
                heldout_checks=heldout_checks,
                resume_count=resume_count,
            ),
        )

    champion = max(evaluated.values(), key=lambda item: (item.metrics.fitness, item.fingerprint))
    return SearchResult(
        generation=generation,
        resume_count=resume_count,
        champion=champion,
        evaluated=tuple(evaluated[key] for key in sorted(evaluated)),
        archive=archive,
        arm_stats=arm_stats,
        heldout_checks=tuple(heldout_checks),
    )
