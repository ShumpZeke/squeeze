from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from typing import Any

import torch


def build_ppl_windows(token_ids: Sequence[int], *, target_tokens_per_window: int) -> torch.Tensor:
    if target_tokens_per_window <= 0:
        raise ValueError("Perplexity windows need a positive target count")
    complete_windows = (len(token_ids) - 1) // target_tokens_per_window
    if complete_windows == 0:
        raise ValueError("Token corpus is too small for one perplexity window")
    usable_count = complete_windows * target_tokens_per_window + 1
    tokens = torch.tensor(token_ids[:usable_count], dtype=torch.long)
    return tokens.unfold(0, target_tokens_per_window + 1, target_tokens_per_window).contiguous()


def fingerprint_token_tensor(tokens: torch.Tensor, metadata: dict[str, Any]) -> str:
    normalized = tokens.detach().to(device="cpu", dtype=torch.int64).contiguous()
    header = {
        "dtype": "int64-le",
        "metadata": metadata,
        "shape": list(normalized.shape),
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(normalized.numpy().astype("<i8", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def build_fixed_windows(
    token_ids: Sequence[int],
    *,
    sample_count: int,
    sequence_length: int,
    seed: int,
) -> torch.Tensor:
    if sample_count <= 0 or sequence_length <= 1:
        raise ValueError("Probe shape must contain samples with at least two tokens")
    eligible_starts = len(token_ids) - sequence_length + 1
    if eligible_starts < sample_count:
        raise ValueError("Token corpus is too small for non-repeated probe starts")

    starts = random.Random(seed).sample(range(eligible_starts), sample_count)
    windows = [token_ids[start : start + sequence_length] for start in starts]
    return torch.tensor(windows, dtype=torch.long)
