import json

import pytest

from squeeze.baselines.manifest import (
    canonical_json_bytes,
    content_sha256,
    validate_baseline_report,
    write_content_addressed_json,
)


def _valid_result(variant_id: str) -> dict[str, object]:
    return {
        "variant_id": variant_id,
        "artifact": {
            "files": [
                {
                    "path": f"artifacts/baselines/{variant_id}/model.onnx",
                    "bytes": 10,
                    "sha256": "a" * 64,
                }
            ],
            "total_bytes": 10,
        },
        "capability_audit": {"accepted": True},
        "metrics": {
            "kl_divergence": 0.0,
            "peak_ram_bytes": 100,
            "perplexity": 2.0,
            "tok_per_s": 3.0,
        },
    }


def _valid_report() -> dict[str, object]:
    return {
        "schema_version": 1,
        "provenance": {
            "config_snapshot": {"seed": 1729},
            "git_commit": "b86c5f2",
            "lockfile_sha256": "b" * 64,
            "probe_sha256": "c" * 64,
            "seed": 1729,
        },
        "results": [
            _valid_result("fp32-reference"),
            _valid_result("uniform-int4"),
            _valid_result("uniform-int8"),
            _valid_result("mixed-edge8-interior4"),
        ],
    }


def test_canonical_hash_is_independent_of_mapping_order() -> None:
    first = {"b": 2, "a": {"d": 4, "c": 3}}
    second = {"a": {"c": 3, "d": 4}, "b": 2}

    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert content_sha256(first) == content_sha256(second)


def test_content_addressed_write_is_idempotent_and_rejects_corruption(tmp_path) -> None:
    payload = {"schema_version": 1, "value": "fixed"}

    first = write_content_addressed_json(tmp_path, "manifest", payload)
    second = write_content_addressed_json(tmp_path, "manifest", payload)

    assert first == second
    assert json.loads(first.read_text(encoding="utf-8")) == payload

    first.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupt"):
        write_content_addressed_json(tmp_path, "manifest", payload)


def test_report_rejects_empty_duplicate_and_failed_capability_results() -> None:
    report = _valid_report()
    validate_baseline_report(report)

    empty = dict(report, results=[])
    with pytest.raises(ValueError, match="exactly"):
        validate_baseline_report(empty)

    duplicate = dict(report, results=[_valid_result("uniform-int4")] * 4)
    with pytest.raises(ValueError, match="duplicate"):
        validate_baseline_report(duplicate)

    failed = _valid_report()
    failed["results"][1]["capability_audit"]["accepted"] = False
    with pytest.raises(ValueError, match="capability"):
        validate_baseline_report(failed)


def test_report_rejects_non_finite_or_empty_metrics_and_artifacts() -> None:
    non_finite = _valid_report()
    non_finite["results"][1]["metrics"]["perplexity"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_baseline_report(non_finite)

    empty_artifact = _valid_report()
    empty_artifact["results"][2]["artifact"]["files"] = []
    with pytest.raises(ValueError, match="artifact"):
        validate_baseline_report(empty_artifact)
