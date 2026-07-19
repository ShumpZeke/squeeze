from squeeze.candidates.grid import LADDER, standard_grid
from squeeze.candidates.gguf_adapter import build_quantize_argv


def test_grid_is_deduplicated_and_valid():
    configs = list(standard_grid("m.gguf"))
    hashes = [c.content_hash() for c in configs]
    assert len(hashes) == len(set(hashes))
    for config in configs:
        assert config.validate() == []


def test_grid_covers_full_ladder_with_and_without_imatrix():
    configs = list(standard_grid("m.gguf"))
    for qtype in LADDER:
        matching = [
            c for c in configs
            if c.quantization.default_type == qtype
            and c.quantization.token_embedding_type is None
            and c.quantization.output_tensor_type is None
            and c.runtime.kv_cache_type == "f16"
        ]
        assert {c.quantization.use_imatrix for c in matching} == {False, True}, qtype


def test_grid_without_imatrix_never_sets_flag():
    configs = list(standard_grid("m.gguf", with_imatrix=False))
    assert all(not c.quantization.use_imatrix for c in configs)


def test_grid_includes_mixed_and_kv_variants():
    configs = list(standard_grid("m.gguf"))
    assert any(c.quantization.token_embedding_type == "Q8_0" for c in configs)
    assert any(c.quantization.output_tensor_type == "Q6_K" for c in configs)
    assert any(c.runtime.kv_cache_type == "q8_0" for c in configs)


def test_every_grid_candidate_builds_an_argv():
    for config in standard_grid("m.gguf"):
        imatrix = "im.dat" if config.quantization.use_imatrix else None
        argv = build_quantize_argv(config, "out.gguf", imatrix_path=imatrix, quantize_exe="q.exe")
        assert argv[0] == "q.exe"
