from types import SimpleNamespace

import numpy as np
import pytest
import torch

from squeeze.baselines.runtime import CachedOnnxModel, throughput_from_trials


class FakeCachedSession:
    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, output_names, feed):
        self.calls.append(feed)
        batch, current = feed["input_ids"].shape
        past_length = feed["past.0.key"].shape[2]
        logits = np.zeros((batch, current, 8), dtype=np.float32)
        logits[..., 3] = 1.0
        cache = np.zeros((batch, 1, past_length + current, 2), dtype=np.float32)
        outputs = [logits, cache, cache.copy()]
        return outputs if output_names is None else [logits]


def test_cached_runtime_uses_empty_past_then_grows_cache() -> None:
    session = FakeCachedSession()
    model = CachedOnnxModel(session, layer_count=1, attention_heads=1, head_dim=2)

    generated = model.generate(
        input_ids=torch.tensor([[1, 2]]),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        max_new_tokens=3,
        do_sample=False,
        use_cache=True,
    )

    assert generated.tolist() == [[1, 2, 3, 3, 3]]
    assert [call["past.0.key"].shape[2] for call in session.calls] == [0, 2, 3]
    assert [call["attention_mask"].shape[1] for call in session.calls] == [2, 3, 4]


def test_forward_returns_logits_only_and_rejects_cache_mode() -> None:
    session = FakeCachedSession()
    model = CachedOnnxModel(session, layer_count=1, attention_heads=1, head_dim=2)

    result = model(
        input_ids=torch.tensor([[1, 2]]),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        use_cache=False,
    )

    assert isinstance(result, SimpleNamespace)
    assert result.logits.shape == (1, 2, 8)
    with pytest.raises(ValueError, match="use_cache=False"):
        model(input_ids=torch.tensor([[1]]), use_cache=True)


def test_throughput_counts_every_fixed_token_trial() -> None:
    assert throughput_from_trials(new_tokens=512, elapsed_seconds=[10.0, 12.0]) == pytest.approx(
        1024 / 22
    )
    with pytest.raises(ValueError):
        throughput_from_trials(new_tokens=0, elapsed_seconds=[1.0])
    with pytest.raises(ValueError):
        throughput_from_trials(new_tokens=1, elapsed_seconds=[0.0])
