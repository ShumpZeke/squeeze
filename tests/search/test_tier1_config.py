from pathlib import Path

import pytest

from squeeze.search.tier1_gguf_pipeline import load_gguf_config
from squeeze.search.tier1_pipeline import (
    load_tier1_config,
    resolve_resume_mode,
    validate_scoped_git_status,
)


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
    assert config.max_perplexity_degradation_percent == 10.0
    assert config.max_peak_ram_bytes == 8 * 1024**3


def test_tier1_provenance_rejects_dirty_runtime_scope() -> None:
    validate_scoped_git_status("")
    with pytest.raises(RuntimeError, match="committed implementation"):
        validate_scoped_git_status(" M squeeze/search/engine.py\n")


def test_gguf_config_uses_stable_decode_repetitions() -> None:
    config = load_gguf_config(PROJECT_ROOT / "configs" / "tier1-gguf-pythia-160m.toml")

    assert config.decode_repetitions == 11
    assert config.benchmark_cooldown_seconds == 30.0
    assert config.max_background_cpu_percent == 10.0
    assert config.clean_cpu_samples == 3
    assert config.joint_output_path.name == "tier1-joint.json"
    assert config.imatrix_tool_path.name == "llama-imatrix.exe"
    assert config.max_perplexity_degradation_percent == 10.0
    assert config.replay_relative_tolerance == 0.02


def test_resume_flag_bootstraps_only_when_checkpoint_is_absent(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tier1.json"

    assert resolve_resume_mode(requested=True, checkpoint_path=checkpoint) is False
    checkpoint.write_text("{}", encoding="utf-8")
    assert resolve_resume_mode(requested=True, checkpoint_path=checkpoint) is True
    assert resolve_resume_mode(requested=False, checkpoint_path=checkpoint) is False
