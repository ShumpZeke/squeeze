from pathlib import Path

import pytest

from squeeze.search.tier1_pipeline import load_tier1_config, validate_scoped_git_status


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_frozen_tier1_config_loads_full_and_smoke_protocols() -> None:
    config = load_tier1_config(PROJECT_ROOT / "configs" / "tier1-pythia-160m.toml")

    assert config.generations == 10
    assert config.islands == 2
    assert config.heldout_interval == 10
    assert config.speed_weight == 0.5
    assert config.local_llm_model == "qwen2.5-0.5b-instruct"
    assert config.smoke().generations == 2
    assert config.smoke().fitness_probe_samples == 4


def test_tier1_provenance_rejects_dirty_runtime_scope() -> None:
    validate_scoped_git_status("")
    with pytest.raises(RuntimeError, match="committed implementation"):
        validate_scoped_git_status(" M squeeze/search/engine.py\n")
