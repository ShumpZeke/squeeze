import json
from io import BytesIO

import pytest

from squeeze.search.proposer import LMStudioProposer, parse_proposal
from squeeze.search.tier1 import INT4_256, INT8, build_schedule, pythia_weight_layout, schedule_assignments


def _schedule():
    return build_schedule({path: INT4_256 for path in pythia_weight_layout()})


def test_local_llm_proposal_is_strict_and_changes_registered_target() -> None:
    payload = json.dumps(
        {
            "target_path": "gpt_neox.layers.8.attention.query_key_value",
            "precision": "int8-dynamic",
        }
    )

    proposed = parse_proposal(payload, _schedule())

    assert proposed.block(
        "gpt_neox.layers.8.attention.query_key_value"
    ).operations[0].strength["bits"] == INT8.bits


def test_local_llm_proposal_rejects_extra_fields_unknown_targets_and_formats() -> None:
    with pytest.raises(ValueError, match="exactly"):
        parse_proposal('{"target_path":"embed_out","precision":"int8-dynamic","why":"x"}', _schedule())
    with pytest.raises(ValueError, match="unknown"):
        parse_proposal('{"target_path":"missing","precision":"int8-dynamic"}', _schedule())
    with pytest.raises(ValueError, match="precision"):
        parse_proposal('{"target_path":"embed_out","precision":"int3"}', _schedule())


def test_local_llm_retries_a_schema_valid_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    payloads = iter(
        [
            {"target_path": "embed_out", "precision": "int4-block256"},
            {
                "target_path": "gpt_neox.layers.8.attention.query_key_value",
                "precision": "int8-dynamic",
            },
        ]
    )

    class Response:
        def __enter__(self):
            content = json.dumps(next(payloads))
            self.stream = BytesIO(
                json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            )
            return self

        def read(self):
            return self.stream.read()

        def __exit__(self, *_):
            return False

    monkeypatch.setattr("squeeze.search.proposer.request.urlopen", lambda *_args, **_kwargs: Response())
    proposer = LMStudioProposer(endpoint="http://127.0.0.1:1234", model="test")

    proposed = proposer.propose(_schedule())

    assert schedule_assignments(proposed)[
        "gpt_neox.layers.8.attention.query_key_value"
    ] == INT8
    assert proposer.stats() == {
        "api_calls": 2,
        "accepted_changes": 1,
        "noop_responses": 1,
        "repaired_noops": 0,
    }


def test_local_llm_repairs_three_noops_but_preserves_chosen_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Response:
        def __enter__(self):
            content = json.dumps({"target_path": "embed_out", "precision": "int4-block256"})
            self.stream = BytesIO(
                json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            )
            return self

        def read(self):
            return self.stream.read()

        def __exit__(self, *_):
            return False

    monkeypatch.setattr("squeeze.search.proposer.request.urlopen", lambda *_args, **_kwargs: Response())
    proposer = LMStudioProposer(endpoint="http://127.0.0.1:1234", model="test")

    proposed = proposer.propose(_schedule())

    assert schedule_assignments(proposed)["embed_out"] == INT8
    assert proposer.stats() == {
        "api_calls": 3,
        "accepted_changes": 1,
        "noop_responses": 3,
        "repaired_noops": 1,
    }

    restored = LMStudioProposer(endpoint="http://127.0.0.1:1234", model="test")
    restored.restore_checkpoint_state(proposer.checkpoint_state())
    assert restored.stats() == proposer.stats()
