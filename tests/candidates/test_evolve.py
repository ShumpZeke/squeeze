import random

from squeeze.candidates.evolve import (
    frontier_population,
    propose,
    schedule_from_candidate,
)
from squeeze.candidates.layer_schedule import LayerSchedule
from squeeze.candidates.store import ExperimentStore


def _schedule(**kwargs) -> LayerSchedule:
    defaults = dict(
        base_type="Q4_K_M",
        block_count=12,
        overrides=((0, "attn_qkv", "q6_k"), (3, "ffn_up", "q5_k")),
    )
    defaults.update(kwargs)
    return LayerSchedule(**defaults)


def test_schedule_round_trips_through_candidate():
    schedule = _schedule()
    config = schedule.to_candidate("m.gguf")
    rebuilt = schedule_from_candidate(config, block_count=12)
    assert rebuilt == schedule


def test_non_blk_patterns_are_not_expressible():
    config = _schedule().to_candidate("m.gguf")
    quant = config.quantization
    hacked = config.__class__(
        source_model=config.source_model,
        quantization=quant.__class__(
            default_type=quant.default_type,
            per_tensor_overrides=(("attn_qkv", "q6_k"),),
            use_imatrix=quant.use_imatrix,
        ),
    )
    assert schedule_from_candidate(hacked, 12) is None


def test_frontier_population_reads_store(tmp_path):
    store = ExperimentStore(tmp_path / "db.sqlite3")
    config = _schedule().to_candidate("m.gguf")
    digest = store.propose(config)
    store.record_measurement(digest, {"quality_loss": 0.1, "model_size_mb": 100.0})
    population = frontier_population(store, block_count=12)
    assert population == [_schedule()]


def test_propose_generates_unseen_valid_deduped(tmp_path):
    store = ExperimentStore(tmp_path / "db.sqlite3")
    base_config = _schedule().to_candidate("m.gguf")
    store.propose(base_config)
    population = [_schedule(), _schedule(overrides=((5, "ffn_down", "q6_k"),))]
    rng = random.Random(42)
    proposals = propose(population, store, "m.gguf", rng, count=5)
    assert len(proposals) == 5
    hashes = [c.content_hash() for c in proposals]
    assert len(hashes) == len(set(hashes))
    assert base_config.content_hash() not in hashes
    for config in proposals:
        assert config.validate() == []


def test_propose_is_deterministic(tmp_path):
    store = ExperimentStore(tmp_path / "db1.sqlite3")
    population = [_schedule()]
    a = propose(population, store, "m.gguf", random.Random(7), count=3)
    store2 = ExperimentStore(tmp_path / "db2.sqlite3")
    b = propose(population, store2, "m.gguf", random.Random(7), count=3)
    assert [c.content_hash() for c in a] == [c.content_hash() for c in b]
