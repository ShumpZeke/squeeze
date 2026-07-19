import pytest

from squeeze.candidates import CandidateConfig, QuantizationSpec, RuntimeSpec, StructureSpec
from squeeze.candidates.gguf_adapter import UnsupportedByAdapter, build_quantize_argv


def _config(**kwargs) -> CandidateConfig:
    defaults = dict(source_model="artifacts/pythia-160m-f16.gguf")
    defaults.update(kwargs)
    return CandidateConfig(**defaults)


def test_minimal_argv():
    argv = build_quantize_argv(_config(), "out.gguf", quantize_exe="llama-quantize.exe")
    assert argv == [
        "llama-quantize.exe",
        "artifacts/pythia-160m-f16.gguf",
        "out.gguf",
        "Q4_K_M",
        "6",
    ]


def test_full_argv_ordering_and_flags():
    config = _config(
        quantization=QuantizationSpec(
            default_type="Q3_K_M",
            token_embedding_type="Q8_0",
            output_tensor_type="Q6_K",
            per_tensor_overrides=(("attn_q", "Q5_K_M"), ("ffn_down", "Q4_K_S")),
            use_imatrix=True,
        ),
        structure=StructureSpec(removed_layers=(7, 3)),
        runtime=RuntimeSpec(threads=4),
    )
    argv = build_quantize_argv(
        config, "out.gguf", imatrix_path="im.dat", quantize_exe="q.exe"
    )
    assert argv[:3] == ["q.exe", "--imatrix", "im.dat"]
    assert "--token-embedding-type" in argv and argv[argv.index("--token-embedding-type") + 1] == "Q8_0"
    assert "--output-tensor-type" in argv and argv[argv.index("--output-tensor-type") + 1] == "Q6_K"
    assert argv.count("--tensor-type") == 2
    assert "attn_q=Q5_K_M" in argv and "ffn_down=Q4_K_S" in argv
    assert argv[argv.index("--prune-layers") + 1] == "3,7"
    assert argv[-4:] == ["artifacts/pythia-160m-f16.gguf", "out.gguf", "Q3_K_M", "4"]


def test_imatrix_flag_requires_path():
    config = _config(quantization=QuantizationSpec(use_imatrix=True))
    with pytest.raises(ValueError, match="imatrix_path"):
        build_quantize_argv(config, "out.gguf")


def test_invalid_config_rejected():
    config = _config(quantization=QuantizationSpec(default_type="Q9_FAKE"))
    with pytest.raises(ValueError, match="invalid candidate"):
        build_quantize_argv(config, "out.gguf")


@pytest.mark.parametrize(
    "structure",
    [
        StructureSpec(removed_heads=((0, 1),)),
        StructureSpec(mlp_reduction=0.5),
        StructureSpec(low_rank_ratio=0.5),
    ],
)
def test_unexpressible_structure_rejected(structure):
    with pytest.raises(UnsupportedByAdapter):
        build_quantize_argv(_config(structure=structure), "out.gguf")
