from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from squeeze.search import tier1_pipeline


def test_stage1_uses_cuda_for_kl_and_cpu_for_cached_decode(
    tmp_path: Path, monkeypatch
) -> None:
    sessions = []

    class Session:
        def __init__(self, provider: str) -> None:
            self.provider = provider

    class Model:
        def __init__(self, session, **_kwargs) -> None:
            self.session = session

        def __call__(self, *, input_ids, **_kwargs):
            assert self.session.provider == "cuda"
            return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 3)))

        def generate(self, *, input_ids, max_new_tokens, **_kwargs):
            assert self.session.provider == "cpu"
            return torch.zeros((input_ids.shape[0], input_ids.shape[1] + max_new_tokens))

    def make(provider):
        session = Session(provider)
        sessions.append(provider)
        return session

    monkeypatch.setattr(tier1_pipeline, "create_cuda_session", lambda *_args, **_kwargs: make("cuda"))
    monkeypatch.setattr(tier1_pipeline, "create_cpu_session", lambda *_args, **_kwargs: make("cpu"))
    monkeypatch.setattr(tier1_pipeline, "CachedOnnxModel", Model)
    monkeypatch.setattr(tier1_pipeline.time, "perf_counter", iter((1.0, 2.0)).__next__)
    reference = tmp_path / "reference.npy"
    np.save(reference, np.zeros((2, 4, 3), dtype=np.float32))
    config = SimpleNamespace(
        threads=1,
        batch_size=2,
        decode_prompt_tokens=4,
        decode_warmups=1,
        decode_new_tokens=2,
    )

    kl, tok_per_s = tier1_pipeline._measure_stage1(
        candidate_path=tmp_path / "model.onnx",
        reference_cache_path=reference,
        probe_windows=torch.ones((2, 4), dtype=torch.int64),
        config=config,
        measure_speed=True,
    )

    assert kl == 0.0
    assert tok_per_s == 2.0
    assert sessions == ["cuda", "cpu"]


def test_stage1_reference_speed_is_measured_once_then_reused(tmp_path: Path) -> None:
    path = tmp_path / "reference-speed.json"
    calls = 0

    def measure():
        nonlocal calls
        calls += 1
        return 0.0, 55.0 + calls

    first = tier1_pipeline._load_or_measure_stage1_reference(
        path=path,
        identity={"probe": "fixed"},
        measure=measure,
    )
    second = tier1_pipeline._load_or_measure_stage1_reference(
        path=path,
        identity={"probe": "fixed"},
        measure=measure,
    )

    assert calls == 1
    assert first == second
    assert second["metrics"]["tok_per_s"] == 56.0
