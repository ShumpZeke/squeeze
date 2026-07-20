import hashlib
import json
import math
from pathlib import Path

import pytest

from squeeze.search.tier1 import (
    INT4_256,
    INT8,
    build_schedule,
    pythia_weight_layout,
    schedule_assignments,
)
from squeeze.meta_optimizer.proposer import (
    ClassicalScheduleEnsemble,
    LearnedScheduleProposer,
    enumerate_single_target_mutations,
    schedule_action_tokens,
    select_active_candidates,
    validation_ensemble_weights,
)


def _write_classical_dataset(root: Path) -> tuple[Path, Path, tuple[tuple[str, ...], ...]]:
    dataset = root / "classical.jsonl"
    manifest = root / "classical.manifest.json"
    labels = ("int4-block128", "int4-block256", "int8-dynamic")
    actions = tuple(
        tuple(labels[(index // (3**position)) % 3] for position in range(4))
        for index in range(14)
    )
    rows = []
    for index, tokens in enumerate(actions):
        split = "train" if index < 10 else "validation" if index < 12 else "test"
        rows.append(
            {
                "schema_version": 1,
                "example_id": f"example-{index}",
                "split_group_id": f"group-{index}",
                "split": split,
                "source": {"sha256": "source"},
                "target": {"evaluation_identity": "eval"},
                "lineage": {"arm": "random", "root_fingerprint": f"root-{index}"},
                "action": {"schedule_fingerprint": f"schedule-{index}"},
                "action_tokens": list(tokens),
                "outcome": {
                    "artifact_bytes": 1000 + index,
                    "kl_divergence": 0.1,
                    "tok_per_s": 100.0,
                    "fitness": 0.1 + index / 20.0,
                },
                "label_mask": {
                    "artifact_bytes": True,
                    "kl_divergence": True,
                    "tok_per_s": True,
                    "fitness": True,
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
                "split_counts": {"train": 10, "validation": 2, "test": 2},
            }
        ),
        encoding="utf-8",
    )
    return dataset, manifest, actions


def _uniform_schedule():
    return build_schedule({path: INT4_256 for path in pythia_weight_layout()})


def test_enumerates_every_legal_single_target_mutation_once() -> None:
    parent = _uniform_schedule()
    candidates = enumerate_single_target_mutations(parent)

    assert len(candidates) == 49 * 2
    assert len({candidate.fingerprint() for candidate in candidates}) == len(candidates)
    parent_assignments = schedule_assignments(parent)
    for candidate in candidates:
        assignments = schedule_assignments(candidate)
        assert sum(
            assignments[path] != parent_assignments[path] for path in pythia_weight_layout()
        ) == 1


class _PreferFirstInt8:
    def score_many(self, action_tokens):
        return tuple(
            (10.0 if tokens[0] == "int8-dynamic" else 0.0, 0.0)
            for tokens in action_tokens
        )


def test_learned_proposer_uses_surrogate_and_returns_typed_schedule() -> None:
    parent = _uniform_schedule()
    proposer = LearnedScheduleProposer(_PreferFirstInt8())

    proposed = proposer.propose(parent)

    tokens = schedule_action_tokens(proposed)
    assert tokens[0] == "int8-dynamic"
    assert proposer.model_id == "squeeze-learned-meta-optimizer"
    assert schedule_assignments(proposed)[sorted(pythia_weight_layout())[0]] == INT8


class _IndexedScores:
    def score_many(self, action_tokens):
        return tuple((float(index), float(len(action_tokens) - index)) for index, _ in enumerate(action_tokens))


def test_active_batch_balances_exploitation_uncertainty_novelty_and_random() -> None:
    parent = _uniform_schedule()
    existing = {enumerate_single_target_mutations(parent)[0].fingerprint()}

    selection = select_active_candidates(
        parents=(parent,),
        scorer=_IndexedScores(),
        existing_fingerprints=existing,
        learned_budget=4,
        random_budget=4,
        seed=1729,
    )

    assert len(selection["learned"]) == 4
    assert len(selection["random"]) == 4
    fingerprints = [item["schedule"].fingerprint() for group in selection.values() for item in group]
    assert len(fingerprints) == len(set(fingerprints))
    assert not set(fingerprints) & existing
    assert [item["selection_role"] for item in selection["learned"]] == [
        "exploit",
        "exploit",
        "uncertainty",
        "novelty",
    ]
    assert all(item["selection_role"] == "matched-random" for item in selection["random"])


def test_active_batch_supports_an_exploit_heavy_role_budget() -> None:
    parent = _uniform_schedule()

    selection = select_active_candidates(
        parents=(parent,),
        scorer=_IndexedScores(),
        existing_fingerprints=set(),
        learned_budget=8,
        random_budget=8,
        seed=1738,
        exploit_count=7,
        uncertainty_count=0,
    )

    assert [item["selection_role"] for item in selection["learned"]] == [
        "exploit",
        "exploit",
        "exploit",
        "exploit",
        "exploit",
        "exploit",
        "exploit",
        "novelty",
    ]


def test_active_batch_rejects_role_counts_larger_than_the_learned_budget() -> None:
    with pytest.raises(ValueError, match="role counts"):
        select_active_candidates(
            parents=(_uniform_schedule(),),
            scorer=_IndexedScores(),
            existing_fingerprints=set(),
            learned_budget=4,
            random_budget=4,
            seed=1729,
            exploit_count=4,
            uncertainty_count=1,
        )


def test_validation_ensemble_weights_favor_strong_replicas_without_test_leakage() -> None:
    reports = (
        {
            "evaluation": {
                "validation": {"pairwise_accuracy": 0.95, "spearman": 0.96},
                "test": {"pairwise_accuracy": 0.0, "spearman": -1.0},
            }
        },
        {
            "evaluation": {
                "validation": {"pairwise_accuracy": 0.55, "spearman": 0.10},
                "test": {"pairwise_accuracy": 1.0, "spearman": 1.0},
            }
        },
        {
            "evaluation": {
                "validation": {"pairwise_accuracy": 0.45, "spearman": -0.05},
                "test": {"pairwise_accuracy": 1.0, "spearman": 1.0},
            }
        },
    )

    weights = validation_ensemble_weights(reports, temperature=0.25)

    assert sum(weights) == pytest.approx(1.0)
    assert weights[0] > weights[1] > weights[2]
    assert weights[0] > 0.70


def test_validation_ensemble_weights_reject_invalid_metrics() -> None:
    with pytest.raises(ValueError, match="validation"):
        validation_ensemble_weights(
            ({"evaluation": {"validation": {"pairwise_accuracy": 1.1, "spearman": 0.0}}},),
            temperature=0.25,
        )


def test_classical_schedule_ensemble_is_deterministic_and_described(
    tmp_path: Path,
) -> None:
    dataset, manifest, actions = _write_classical_dataset(tmp_path)
    first = ClassicalScheduleEnsemble(
        dataset_path=dataset,
        manifest_path=manifest,
        seed=1745,
        tree_count=32,
    )
    second = ClassicalScheduleEnsemble(
        dataset_path=dataset,
        manifest_path=manifest,
        seed=1745,
        tree_count=32,
    )

    first_scores = first.score_many(actions[10:14])
    second_scores = second.score_many(actions[10:14])

    for first_score, second_score in zip(first_scores, second_scores, strict=True):
        assert first_score == pytest.approx(second_score)
    assert all(math.isfinite(mean) and uncertainty >= 0 for mean, uncertainty in first_scores)
    descriptor = first.descriptor()
    assert descriptor["kind"] == "classical-standardized-ensemble-v1"
    assert descriptor["unique_training_actions"] == 10
    assert descriptor["positive_training_actions"] == 10
    assert [member["name"] for member in descriptor["members"]] == [
        "positive-ridgecv",
        "random-forest",
        "extra-trees",
    ]

    with pytest.raises(ValueError, match="unseen action"):
        first.score_many((("not-a-real-action",) * 4,))
