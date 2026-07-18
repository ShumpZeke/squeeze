from pathlib import Path

import pytest

from squeeze.search.pipeline import load_config, validate_scoped_git_status


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_frozen_one_block_config_loads() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "one-block-pythia-160m.toml")

    assert config.seed == 1729
    assert config.probe_samples == 128
    assert config.probe_sequence_length == 64
    assert config.size_weight == 1.0
    assert config.kl_weight == 2.0
    assert config.output_path == Path("reports/one-block.json")


def test_m5_provenance_rejects_dirty_runtime_scope() -> None:
    validate_scoped_git_status("")
    with pytest.raises(RuntimeError, match="committed implementation"):
        validate_scoped_git_status("?? squeeze/search/untracked.py\n")
