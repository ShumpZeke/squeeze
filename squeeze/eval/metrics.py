from __future__ import annotations

import math

import torch
import torch.nn.functional as functional


def perplexity_from_nll(total_nll: float, token_count: int) -> float:
    if token_count <= 0:
        raise ValueError("Perplexity requires at least one target token")
    return math.exp(total_nll / token_count)


def causal_nll_sum(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[float, int]:
    if logits.shape[:-1] != input_ids.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("Logits, input IDs, and attention mask have incompatible shapes")

    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = input_ids[:, 1:]
    valid_targets = attention_mask[:, 1:].bool()
    losses = functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
    ).reshape_as(shifted_labels)
    selected = losses.masked_select(valid_targets)
    if selected.numel() == 0:
        raise ValueError("Perplexity batch has no valid target tokens")
    return float(selected.double().sum().item()), int(selected.numel())


def mean_kl_divergence(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    token_mask: torch.Tensor,
) -> float:
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError("Reference and candidate logits must have identical shapes")
    if token_mask.shape != reference_logits.shape[:-1]:
        raise ValueError("Token mask must match the logits' token dimensions")

    reference_log_probs = reference_logits.float().log_softmax(dim=-1)
    candidate_log_probs = candidate_logits.float().log_softmax(dim=-1)
    per_token = functional.kl_div(
        candidate_log_probs,
        reference_log_probs,
        reduction="none",
        log_target=True,
    ).sum(dim=-1)
    selected = per_token.masked_select(token_mask.bool())
    if selected.numel() == 0:
        raise ValueError("KL token mask selects no tokens")
    return float(selected.mean().item())


def symmetric_relative_drift(first: float, second: float) -> float:
    scale = (abs(first) + abs(second)) / 2.0
    if scale == 0.0:
        return 0.0
    return abs(first - second) / scale
