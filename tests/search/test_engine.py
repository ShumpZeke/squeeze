from pathlib import Path

import pytest

from squeeze.search.checkpoint import load_checkpoint
from squeeze.search.engine import CandidateMetrics, SearchProtocol, run_evolution
from squeeze.search.tier1 import INT4_256, INT8, build_schedule, pythia_weight_layout


def _seeds():
    base = {path: INT4_256 for path in pythia_weight_layout()}
    protected = dict(base)
    protected["gpt_neox.layers.8.attention.query_key_value"] = INT8
    return (build_schedule(base), build_schedule(protected))


def _evaluate(schedule):
    int8 = sum(
        block.operations[0].strength["bits"] == 8 for block in schedule.blocks
    )
    protected = schedule.block(
        "gpt_neox.layers.8.attention.query_key_value"
    ).operations[0].strength["bits"] == 8
    kl = 1.95 if protected else 2.0 + int8 / 100
    artifact_bytes = 219_000_000 + int8 * 1_000_000
    return CandidateMetrics(
        artifact_bytes=artifact_bytes,
        kl_divergence=kl,
        tok_per_s=170.0 - int8,
        fitness=1.0 - kl,
    )


class FixedProposer:
    model_id = "test-local-llm"

    def propose(self, schedule, **_):
        assignments = {
            block.path: (
                INT8
                if block.path == "gpt_neox.layers.8.attention.query_key_value"
                else INT4_256
            )
            for block in schedule.blocks
        }
        return build_schedule(assignments)


def test_two_islands_measure_both_arms_and_checkpoint_resume(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    protocol = SearchProtocol(
        seed=1729,
        generations=2,
        island_count=2,
        elites_per_island=2,
        heldout_interval=10,
    )

    first = run_evolution(
        protocol=protocol,
        seeds=_seeds(),
        evaluate=_evaluate,
        evaluate_heldout=lambda schedule: _evaluate(schedule).kl_divergence,
        proposer=FixedProposer(),
        checkpoint_path=checkpoint,
    )

    assert first.generation == 2
    assert first.arm_stats["random"]["proposals"] > 0
    assert first.arm_stats["local-llm"]["proposals"] > 0
    assert len(first.archive.entries()) >= 2
    assert load_checkpoint(checkpoint)["generation"] == 2

    resumed = run_evolution(
        protocol=SearchProtocol(**{**protocol.__dict__, "generations": 3}),
        seeds=_seeds(),
        evaluate=_evaluate,
        evaluate_heldout=lambda schedule: _evaluate(schedule).kl_divergence,
        proposer=FixedProposer(),
        checkpoint_path=checkpoint,
        resume=True,
    )
    assert resumed.generation == 3
    assert resumed.resume_count == 1
    assert load_checkpoint(checkpoint)["resume_count"] == 1


def test_forced_mid_generation_interruption_resumes_from_last_atomic_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "interrupted.json"
    clean_checkpoint = tmp_path / "clean.json"
    protocol = SearchProtocol(
        seed=1729,
        generations=2,
        island_count=2,
        elites_per_island=2,
        heldout_interval=10,
    )
    mutation = build_schedule(
        {
            path: (INT8 if index == 1 else INT4_256)
            for index, path in enumerate(pythia_weight_layout())
        }
    )
    monkeypatch.setattr("squeeze.search.engine.mutate_random", lambda *_: mutation)
    calls = 0

    def interrupted_evaluate(schedule):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("forced interruption")
        return _evaluate(schedule)

    with pytest.raises(RuntimeError, match="forced interruption"):
        run_evolution(
            protocol=protocol,
            seeds=_seeds(),
            evaluate=interrupted_evaluate,
            evaluate_heldout=lambda schedule: _evaluate(schedule).kl_divergence,
            proposer=FixedProposer(),
            checkpoint_path=checkpoint,
        )
    assert load_checkpoint(checkpoint)["generation"] == 0

    resumed = run_evolution(
        protocol=protocol,
        seeds=_seeds(),
        evaluate=_evaluate,
        evaluate_heldout=lambda schedule: _evaluate(schedule).kl_divergence,
        proposer=FixedProposer(),
        checkpoint_path=checkpoint,
        resume=True,
    )
    clean = run_evolution(
        protocol=protocol,
        seeds=_seeds(),
        evaluate=_evaluate,
        evaluate_heldout=lambda schedule: _evaluate(schedule).kl_divergence,
        proposer=FixedProposer(),
        checkpoint_path=clean_checkpoint,
    )

    assert resumed.resume_count == 1
    assert resumed.champion.fingerprint == clean.champion.fingerprint
    assert resumed.arm_stats == clean.arm_stats
    assert resumed.archive.to_dict() == clean.archive.to_dict()


def test_generation_ten_runs_heldout_check(tmp_path: Path) -> None:
    result = run_evolution(
        protocol=SearchProtocol(
            seed=3,
            generations=10,
            island_count=2,
            elites_per_island=2,
            heldout_interval=10,
        ),
        seeds=_seeds(),
        evaluate=_evaluate,
        evaluate_heldout=lambda schedule: _evaluate(schedule).kl_divergence * 1.01,
        proposer=FixedProposer(),
        checkpoint_path=tmp_path / "heldout.json",
    )

    assert result.heldout_checks == (
        {
            "generation": 10,
            "fitness_probe_kl": result.champion.metrics.kl_divergence,
            "heldout_probe_kl": result.champion.metrics.kl_divergence * 1.01,
            "passed": True,
        },
    )
