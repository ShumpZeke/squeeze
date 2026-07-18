from squeeze.search.tier1 import (
    INT4_256,
    INT8,
    build_schedule,
    pythia_weight_layout,
    schedule_assignments,
)
from squeeze.meta_optimizer.proposer import (
    LearnedScheduleProposer,
    enumerate_single_target_mutations,
    schedule_action_tokens,
    select_active_candidates,
)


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
