import torch

from squeeze.eval.data import build_fixed_windows, build_ppl_windows, fingerprint_token_tensor


def test_probe_windows_repeat_for_same_seed() -> None:
    tokens = list(range(100))

    assert torch.equal(
        build_fixed_windows(tokens, sample_count=4, sequence_length=8, seed=1729),
        build_fixed_windows(tokens, sample_count=4, sequence_length=8, seed=1729),
    )


def test_token_fingerprint_uses_canonical_metadata_order() -> None:
    tokens = torch.tensor([[1, 2], [3, 4]])

    assert fingerprint_token_tensor(tokens, {"split": "test", "seed": 7}) == fingerprint_token_tensor(
        tokens, {"seed": 7, "split": "test"}
    )


def test_perplexity_windows_cover_boundary_targets_once() -> None:
    assert torch.equal(
        build_ppl_windows(list(range(9)), target_tokens_per_window=4),
        torch.tensor([[0, 1, 2, 3, 4], [4, 5, 6, 7, 8]]),
    )
