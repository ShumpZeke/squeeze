from copy import deepcopy

import pytest

from squeeze.search.report import validate_one_block_report


def _artifact(index: int) -> dict[str, object]:
    return {
        "files": [
            {
                "path": f"artifacts/search/m5/candidates/{index}/model.onnx",
                "bytes": 100 + index,
                "sha256": f"{index + 1:064x}",
            }
        ],
        "total_bytes": 100 + index,
    }


def _evaluation(index: int) -> dict[str, object]:
    path = f"gpt_neox.layers.{index}"
    return {
        "protected_block": path,
        "schedule": {"schema_version": 1},
        "schedule_fingerprint": f"{index + 20:064x}",
        "onnx_schedule": {f"node-{index}-protected": "int8", f"node-{index}-compressed": "int4"},
        "artifact": _artifact(index),
        "artifact_manifest": {
            "path": f"artifacts/search/m5/candidates/{index}/manifest.json",
            "sha256": f"{index + 40:064x}",
        },
        "capability_audit": {
            "accepted": True,
            "dense_fallback_credit": False,
            "scheduled_counts": {"int4": 44, "int8": 5},
        },
        "metrics": {"artifact_bytes": 100 + index, "kl_divergence": index / 100},
        "fitness": 1.0 - index / 10,
    }


def _report() -> dict[str, object]:
    evaluations = [_evaluation(index) for index in range(12)]
    return {
        "schema_version": 1,
        "milestone": "M5-one-block-genome-evaluator",
        "provenance": {
            "config_snapshot": {"seed": 1729},
            "git_commit": "abcdef0",
            "lockfile_sha256": "a" * 64,
            "probe_sha256": "b" * 64,
            "seed": 1729,
        },
        "reference": {"source_fp16_bytes": 374_998_696},
        "evaluations": evaluations,
        "champion": {
            "protected_block": "gpt_neox.layers.0",
            "schedule_fingerprint": evaluations[0]["schedule_fingerprint"],
            "fitness": evaluations[0]["fitness"],
        },
        "empirical_sensitivity": {
            "definition": "lower measured KL when protected means more sensitive",
            "ordered_blocks": [f"gpt_neox.layers.{index}" for index in range(12)],
            "best_protected_block": "gpt_neox.layers.0",
            "champion_matches_best": True,
        },
    }


def test_one_block_report_requires_twelve_real_unique_candidates() -> None:
    report = _report()
    validate_one_block_report(report)

    duplicate = deepcopy(report)
    duplicate["evaluations"][1]["protected_block"] = "gpt_neox.layers.0"
    with pytest.raises(ValueError, match="one result per transformer block"):
        validate_one_block_report(duplicate)


def test_one_block_report_rejects_wrong_champion_and_dense_credit() -> None:
    wrong = deepcopy(_report())
    wrong["champion"]["protected_block"] = "gpt_neox.layers.3"
    with pytest.raises(ValueError, match="maximum measured fitness"):
        validate_one_block_report(wrong)

    dense = deepcopy(_report())
    dense["evaluations"][0]["capability_audit"]["dense_fallback_credit"] = True
    with pytest.raises(ValueError, match="dense fallback"):
        validate_one_block_report(dense)
