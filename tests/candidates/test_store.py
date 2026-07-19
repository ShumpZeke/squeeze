from squeeze.candidates import CandidateConfig, QuantizationSpec
from squeeze.candidates.store import ExperimentStore


def _config(default_type: str = "Q4_K_M") -> CandidateConfig:
    return CandidateConfig(
        source_model="m.gguf", quantization=QuantizationSpec(default_type=default_type)
    )


def _store(tmp_path):
    return ExperimentStore(tmp_path / "exp.sqlite3")


def test_propose_dedupes_by_content_hash(tmp_path):
    store = _store(tmp_path)
    first = store.propose(_config())
    second = store.propose(_config())
    assert first == second
    assert store.seen(_config())
    assert not store.seen(_config("Q3_K_M"))


def test_round_trip_record(tmp_path):
    store = _store(tmp_path)
    digest = store.propose(_config())
    store.mark_running(digest)
    store.record_measurement(
        digest,
        {"quality_loss": 0.05, "model_size_mb": 110.0},
        artifact_path="out.gguf",
        artifact_sha256="ab" * 32,
    )
    record = store.get(digest)
    assert record.status == "measured"
    assert record.config == _config()
    assert record.metrics["quality_loss"] == 0.05
    assert record.artifact_sha256 == "ab" * 32


def test_failure_recorded_and_queryable(tmp_path):
    store = _store(tmp_path)
    digest = store.propose(_config("Q2_K"))
    store.record_failure(digest, "quantize returned 1")
    assert digest in store.failed_hashes()
    assert store.get(digest).failure_reason == "quantize returned 1"


def test_pareto_frontier_minimizes_all_objectives(tmp_path):
    store = _store(tmp_path)
    objectives = ("quality_loss", "model_size_mb")
    cases = {
        "Q8_0": {"quality_loss": 0.01, "model_size_mb": 170.0},
        "Q4_K_M": {"quality_loss": 0.05, "model_size_mb": 110.0},
        "Q4_K_S": {"quality_loss": 0.06, "model_size_mb": 111.0},  # dominated by Q4_K_M
        "Q2_K": {"quality_loss": 0.30, "model_size_mb": 70.0},
    }
    for qtype, metrics in cases.items():
        digest = store.propose(_config(qtype))
        store.record_measurement(digest, metrics)
    frontier_types = {
        r.config.quantization.default_type
        for r in store.pareto_frontier(objectives)
    }
    assert frontier_types == {"Q8_0", "Q4_K_M", "Q2_K"}


def test_pareto_excludes_incomplete_metrics(tmp_path):
    store = _store(tmp_path)
    digest = store.propose(_config())
    store.record_measurement(digest, {"quality_loss": 0.05})
    assert store.pareto_frontier(("quality_loss", "model_size_mb")) == []
