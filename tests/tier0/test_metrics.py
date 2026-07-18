import pytest
import torch

from squeeze.eval.metrics import (
    causal_nll_sum,
    mean_kl_divergence,
    perplexity_from_nll,
    symmetric_relative_drift,
)


def test_relative_drift_is_order_independent() -> None:
    assert symmetric_relative_drift(98.0, 100.0) == symmetric_relative_drift(100.0, 98.0)


def test_identical_logits_have_zero_kl() -> None:
    logits = torch.tensor([[[1.0, 2.0], [3.0, -1.0]]])
    mask = torch.tensor([[True, True]])

    assert mean_kl_divergence(logits, logits.clone(), mask) == pytest.approx(0.0, abs=1e-7)


def test_causal_nll_scores_only_next_tokens() -> None:
    logits = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [9.0, -9.0]]])
    input_ids = torch.tensor([[0, 1, 0]])
    attention_mask = torch.tensor([[1, 1, 1]])

    assert causal_nll_sum(logits, input_ids, attention_mask) == pytest.approx(
        (0.8200752, 2), abs=1e-6
    )


def test_perplexity_is_exponentiated_mean_nll() -> None:
    assert perplexity_from_nll(total_nll=4.0, token_count=2) == pytest.approx(7.3890561)
