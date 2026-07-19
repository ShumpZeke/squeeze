from squeeze.candidates import (
    CandidateConfig,
    QuantizationSpec,
    RecoverySpec,
    RuntimeSpec,
    StructureSpec,
)


def _valid_config() -> CandidateConfig:
    return CandidateConfig(
        source_model="artifacts/pythia-160m-f16.gguf",
        quantization=QuantizationSpec(
            default_type="Q4_K_M",
            token_embedding_type="Q8_0",
            output_tensor_type="Q6_K",
            per_tensor_overrides=(("attn", "Q5_K_M"),),
            use_imatrix=True,
        ),
        structure=StructureSpec(removed_layers=(3,), mlp_reduction=0.25),
        runtime=RuntimeSpec(kv_cache_type="q8_0", threads=6),
    )


def test_valid_config_has_no_errors():
    assert _valid_config().validate() == []


def test_round_trip_preserves_identity():
    config = _valid_config()
    rebuilt = CandidateConfig.from_dict(config.to_dict())
    assert rebuilt == config
    assert rebuilt.content_hash() == config.content_hash()


def test_round_trip_from_json_lists():
    config = _valid_config()
    import json

    data = json.loads(config.canonical_json())
    assert isinstance(data["structure"]["removed_layers"], list)
    rebuilt = CandidateConfig.from_dict(data)
    assert rebuilt.content_hash() == config.content_hash()


def test_hash_changes_with_any_field():
    base = _valid_config()
    changed = CandidateConfig.from_dict(
        {**base.to_dict(), "runtime": {**base.to_dict()["runtime"], "threads": 4}}
    )
    assert changed.content_hash() != base.content_hash()


def test_unknown_quant_type_rejected():
    config = CandidateConfig(
        source_model="m.gguf",
        quantization=QuantizationSpec(default_type="Q9_FAKE"),
    )
    assert any("unsupported quant type" in e for e in config.validate())


def test_unknown_per_tensor_override_rejected():
    config = CandidateConfig(
        source_model="m.gguf",
        quantization=QuantizationSpec(per_tensor_overrides=(("mlp", "INT3_MAGIC"),)),
    )
    assert any("per_tensor_overrides" in e for e in config.validate())


def test_unknown_kv_cache_rejected():
    config = CandidateConfig(
        source_model="m.gguf", runtime=RuntimeSpec(kv_cache_type="q2_k")
    )
    assert any("kv_cache_type" in e for e in config.validate())


def test_structure_bounds_rejected():
    config = CandidateConfig(
        source_model="m.gguf",
        structure=StructureSpec(removed_layers=(2, 2), mlp_reduction=1.0, low_rank_ratio=0.0),
    )
    errors = config.validate()
    assert any("duplicates" in e for e in errors)
    assert any("mlp_reduction" in e for e in errors)
    assert any("low_rank_ratio" in e for e in errors)


def test_recovery_consistency_rejected():
    on_without_steps = CandidateConfig(
        source_model="m.gguf", recovery=RecoverySpec(enabled=True, steps=0)
    )
    off_with_steps = CandidateConfig(
        source_model="m.gguf", recovery=RecoverySpec(enabled=False, steps=5)
    )
    assert any("steps < 1" in e for e in on_without_steps.validate())
    assert any("steps set while disabled" in e for e in off_with_steps.validate())
