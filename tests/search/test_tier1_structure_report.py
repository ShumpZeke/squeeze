from copy import deepcopy
import hashlib

import pytest

from squeeze.baselines.manifest import canonical_json_bytes
from squeeze.search.tier1_structure_report import validate_tier1_structure_report


SHA = "a" * 64


def _receipt(path: str) -> dict:
    return {"path": path, "bytes": 100, "sha256": SHA}


def _report() -> dict:
    source = _receipt("reports/tier1.json")
    checkpoint = _receipt("checkpoints/tier1.json")
    components = {
        "source_report": source,
        "checkpoint": checkpoint,
        "config_snapshot": {"generations": 10},
        "lockfile_sha256": SHA,
        "probe_sha256": SHA,
        "seed": 1729,
    }
    return {
        "schema_version": 1,
        "milestone": "M6-tier1-search-mechanics",
        "source_report": source,
        "checkpoint": checkpoint,
        "provenance": {
            "git_commit": "commit",
            "lockfile_sha256": SHA,
            "probe_sha256": SHA,
            "seed": 1729,
            "evaluation_identity_components": components,
            "evaluation_identity": hashlib.sha256(
                canonical_json_bytes(components)
            ).hexdigest(),
        },
        "search": {
            "generation": 10,
            "islands": 2,
            "resume_count": 1,
            "candidate_count": 45,
            "archive": {"cell_count": 26},
            "arm_stats": {
                "random": {"proposals": 20, "wins": 8},
                "local-llm": {"proposals": 20, "wins": 8},
            },
            "heldout_checks": [{"generation": 10, "passed": True}],
        },
        "local_llm": {
            "model": "qwen2.5-0.5b-instruct",
            "api_calls": 20,
            "accepted_changes": 20,
        },
    }


def test_structural_report_validates_independent_search_mechanics() -> None:
    validate_tier1_structure_report(_report())


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda report: report["search"].update({"resume_count": 0}), "resume"),
        (lambda report: report["search"]["archive"].update({"cell_count": 1}), "MAP-Elites"),
        (lambda report: report["search"]["heldout_checks"][0].update({"passed": False}), "held-out"),
        (lambda report: report["search"]["arm_stats"]["local-llm"].update({"proposals": 0}), "mutation arm"),
    ],
)
def test_structural_report_fails_closed_on_missing_mechanics(mutate, message: str) -> None:
    report = deepcopy(_report())
    mutate(report)
    with pytest.raises(ValueError, match=message):
        validate_tier1_structure_report(report)
