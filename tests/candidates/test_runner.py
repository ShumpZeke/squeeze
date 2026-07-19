import json

import pytest

from squeeze.candidates import CandidateConfig, QuantizationSpec, RuntimeSpec, StructureSpec
from squeeze.candidates.runner import ToolPaths, measure_candidate, run_candidates
from squeeze.candidates.store import ExperimentStore

PPL_OUTPUT = """
Mean PPL(Q)               : 25.123456
Mean PPL(base)            : 23.000000
Mean PPL(Q)/PPL(base)     : 1.092324
Mean    KLD: 0.210799
Maximum KLD: 3.100000
Same top p: 84.50
"""

BENCH_OUTPUT = json.dumps(
    [
        {"n_prompt": 512, "n_gen": 0, "avg_ts": 900.0},
        {"n_prompt": 0, "n_gen": 64, "avg_ts": 400.0},
    ]
)


def _config(**kwargs) -> CandidateConfig:
    defaults = dict(source_model="m.gguf")
    defaults.update(kwargs)
    return CandidateConfig(**defaults)


def _fake_tools(tmp_path):
    return ToolPaths(
        quantize_exe=tmp_path / "quantize.exe",
        perplexity_exe=tmp_path / "ppl.exe",
        bench_exe=tmp_path / "bench.exe",
    )


def test_measure_candidate_parses_and_derives(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x" * (2 * 1024 * 1024))
    calls = []

    def run_tool(argv):
        calls.append(argv)
        if "ppl.exe" in argv[0]:
            return 0, PPL_OUTPUT, ""
        return 0, BENCH_OUTPUT, ""

    metrics = measure_candidate(
        _config(), model, tmp_path / "logits.dat", _fake_tools(tmp_path), run_tool=run_tool
    )
    assert metrics["protocol"] == "exploratory-v1"
    assert metrics["quality_loss"] == pytest.approx(0.210799)
    assert metrics["decode_tok_per_s"] == 400.0
    assert metrics["decode_time_per_token_ms"] == pytest.approx(2.5)
    assert metrics["model_size_mb"] == pytest.approx(2.0)
    assert len(calls) == 2


def test_measure_candidate_passes_kv_cache_flags(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x")
    seen_bench_argv = {}

    def run_tool(argv):
        if "bench.exe" in argv[0]:
            seen_bench_argv["argv"] = argv
            return 0, BENCH_OUTPUT, ""
        return 0, PPL_OUTPUT, ""

    config = _config(runtime=RuntimeSpec(kv_cache_type="q8_0"))
    measure_candidate(config, model, tmp_path / "l.dat", _fake_tools(tmp_path), run_tool=run_tool)
    argv = seen_bench_argv["argv"]
    assert argv[argv.index("-ctk") + 1] == "q8_0"
    assert argv[argv.index("-ctv") + 1] == "q8_0"


def test_measure_candidate_raises_on_tool_failure(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x")

    def run_tool(argv):
        return 1, "", "boom"

    with pytest.raises(RuntimeError, match="llama-perplexity failed"):
        measure_candidate(
            _config(), model, tmp_path / "l.dat", _fake_tools(tmp_path), run_tool=run_tool
        )


def test_run_candidates_records_outcomes(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path / "db.sqlite3")
    good = _config()
    unsupported = _config(structure=StructureSpec(mlp_reduction=0.5))
    failing = _config(quantization=QuantizationSpec(default_type="Q2_K"))

    def fake_run_quantize(config, output_path, imatrix_path=None, quantize_exe=None):
        from squeeze.candidates.gguf_adapter import QuantizeResult, UnsupportedByAdapter

        if config.structure.mlp_reduction != 0.0:
            raise UnsupportedByAdapter("llama-quantize cannot express: mlp_reduction")
        if config.quantization.default_type == "Q2_K":
            return QuantizeResult((), 1, str(output_path), None, None, "bad tensor")
        output_path = __import__("pathlib").Path(output_path)
        output_path.write_bytes(b"y" * 1024)
        return QuantizeResult((), 0, str(output_path), 1024, "ff" * 32, "")

    monkeypatch.setattr("squeeze.candidates.runner.run_quantize", fake_run_quantize)

    def run_tool(argv):
        if "ppl" in argv[0]:
            return 0, PPL_OUTPUT, ""
        return 0, BENCH_OUTPUT, ""

    summary = run_candidates(
        [good, unsupported, failing, good],
        store,
        workdir=tmp_path / "work",
        logits_path=tmp_path / "logits.dat",
        tools=_fake_tools(tmp_path),
        run_tool=run_tool,
    )
    assert summary == {
        "measured": 1,
        "failed": 1,
        "skipped_seen": 1,
        "skipped_unsupported": 1,
    }
    record = store.get(good.content_hash())
    assert record.status == "measured"
    assert record.metrics["quality_loss"] == pytest.approx(0.210799)
    assert store.get(failing.content_hash()).status == "failed"
    assert "unsupported-by-adapter" in store.get(unsupported.content_hash()).failure_reason
