import pytest

from squeeze.genome import default_pythia_layout
from squeeze.search.one_block import build_one_block_anchor, one_block_candidates
from squeeze.verify.one_block import verify_schedule_identity


def test_verifier_recomputes_schedule_fingerprint() -> None:
    schedule = one_block_candidates(
        build_one_block_anchor(default_pythia_layout()),
        default_pythia_layout(),
    )[4]
    evaluation = {
        "protected_block": "gpt_neox.layers.4",
        "schedule": schedule.canonical_dict(),
        "schedule_fingerprint": schedule.fingerprint(),
    }

    assert verify_schedule_identity(evaluation).fingerprint() == schedule.fingerprint()

    evaluation["schedule_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        verify_schedule_identity(evaluation)
