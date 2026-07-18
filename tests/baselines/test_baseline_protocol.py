"""Protocol contracts unique to the M4 baseline harness."""

from dataclasses import asdict
from pathlib import Path

import pytest

from squeeze.baselines.pipeline import (
    REQUIRED_VARIANTS,
    BaselineProtocol,
    build_provenance,
    resolve_output_path,
    validate_scoped_git_status,
    validate_request,
)


def test_full_protocol_is_fixed_and_smoke_is_bounded() -> None:
    full = BaselineProtocol()
    smoke = BaselineProtocol.smoke_test()

    assert full.decode_new_tokens >= 512
    assert full.decode_warmups >= 2
    assert full.decode_repetitions >= 3
    assert full.provider == "CPUExecutionProvider"
    assert smoke.ppl_max_windows == 4
    assert smoke.probe_samples == 4
    assert smoke.decode_new_tokens == 8


def test_request_is_model_and_cpu_frozen() -> None:
    validate_request("EleutherAI/pythia-160m", "cpu")
    with pytest.raises(ValueError, match="model"):
        validate_request("EleutherAI/pythia-70m", "cpu")
    with pytest.raises(ValueError, match="device"):
        validate_request("EleutherAI/pythia-160m", "cuda")


def test_permanent_baseline_set_is_exact() -> None:
    assert REQUIRED_VARIANTS == (
        "fp32-reference",
        "uniform-int4",
        "uniform-int8",
        "mixed-edge8-interior4",
    )


def test_provenance_contains_frozen_quintuple() -> None:
    protocol = BaselineProtocol()
    provenance = build_provenance(
        protocol=protocol,
        git_commit="deadbeef",
        lockfile_sha256="a" * 64,
        probe_sha256="b" * 64,
    )

    assert provenance == {
        "config_snapshot": asdict(protocol),
        "git_commit": "deadbeef",
        "lockfile_sha256": "a" * 64,
        "probe_sha256": "b" * 64,
        "seed": protocol.seed,
    }


def test_relative_output_is_rooted_in_repo_and_external_output_is_rejected(tmp_path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    assert resolve_output_path(project, Path("reports/baselines.json")) == (
        project / "reports" / "baselines.json"
    ).resolve()
    with pytest.raises(ValueError, match="inside the project"):
        resolve_output_path(project, tmp_path / "outside.json")


def test_baseline_run_rejects_dirty_or_untracked_implementation_scope() -> None:
    validate_scoped_git_status("")
    with pytest.raises(RuntimeError, match="committed implementation"):
        validate_scoped_git_status("?? squeeze/baselines/new.py\n")
    with pytest.raises(RuntimeError, match="committed implementation"):
        validate_scoped_git_status(" M requirements/baselines.txt\n")
