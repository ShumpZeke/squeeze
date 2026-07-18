import pytest

from squeeze.search.tier1 import INT4_256, INT8, build_schedule, pythia_weight_layout
from squeeze.verify.tier1 import verify_schedule_identity


def test_tier1_verifier_recomputes_schedule_and_node_mapping() -> None:
    assignments = {path: INT4_256 for path in pythia_weight_layout()}
    assignments["gpt_neox.layers.8.attention.query_key_value"] = INT8
    schedule = build_schedule(assignments)
    evaluation = {
        "schedule": schedule.canonical_dict(),
        "schedule_fingerprint": schedule.fingerprint(),
    }

    assert verify_schedule_identity(evaluation).fingerprint() == schedule.fingerprint()

    evaluation["schedule_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        verify_schedule_identity(evaluation)
