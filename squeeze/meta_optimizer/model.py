from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MetaOptimizerOutput:
    action_logits: Tensor
    metrics: Tensor
    value: Tensor


@dataclass(frozen=True)
class MultiTaskBatch:
    action_ids: Tensor
    masked_action_targets: Tensor
    metric_targets: Tensor
    metric_mask: Tensor
    fitness: Tensor
    fitness_mask: Tensor


class MetaOptimizerModel(nn.Module):
    """A compact schedule-native Transformer with policy and surrogate heads."""

    def __init__(
        self,
        *,
        vocab_size: int,
        max_nodes: int,
        metric_count: int,
        d_model: int,
        nhead: int,
        encoder_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if vocab_size < 3:
            raise ValueError("vocab_size must include pad, mask, and at least one action")
        if max_nodes < 1:
            raise ValueError("max_nodes must be positive")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.vocab_size = vocab_size
        self.max_nodes = max_nodes
        self.metric_count = metric_count
        self.action_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_nodes, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=encoder_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, vocab_size)
        self.metric_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, metric_count),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, action_ids: Tensor) -> MetaOptimizerOutput:
        if action_ids.ndim != 2:
            raise ValueError("action_ids must have shape [batch, nodes]")
        batch_size, node_count = action_ids.shape
        if node_count > self.max_nodes:
            raise ValueError(
                f"received {node_count} nodes but model max_nodes is {self.max_nodes}"
            )
        positions = torch.arange(node_count, device=action_ids.device)
        hidden = self.action_embedding(action_ids) + self.position_embedding(positions)[
            None, :, :
        ]
        padding_mask = action_ids.eq(0)
        hidden = self.encoder(hidden, src_key_padding_mask=padding_mask)
        hidden = self.final_norm(hidden)
        valid = (~padding_mask).to(hidden.dtype).unsqueeze(-1)
        denominator = valid.sum(dim=1).clamp_min(1.0)
        pooled = (hidden * valid).sum(dim=1) / denominator
        return MetaOptimizerOutput(
            action_logits=self.action_head(hidden),
            metrics=self.metric_head(pooled),
            value=self.value_head(pooled).squeeze(-1),
        )


def _zero_like(output: MetaOptimizerOutput) -> Tensor:
    return output.value.sum() * 0.0


def compute_multitask_loss(
    output: MetaOptimizerOutput,
    batch: MultiTaskBatch,
    *,
    metric_weight: float,
    masked_weight: float,
    ranking_weight: float,
    ranking_margin: float,
    preference_weight: float = 0.0,
    preference_margin: float = 0.0,
    preference_temperature: float = 1.0,
) -> dict[str, Tensor]:
    if batch.metric_targets.shape != output.metrics.shape:
        raise ValueError("metric target shape does not match model output")
    if batch.metric_mask.shape != output.metrics.shape:
        raise ValueError("metric mask shape does not match model output")
    if batch.masked_action_targets.shape != output.action_logits.shape[:2]:
        raise ValueError("masked action target shape does not match model output")

    if batch.metric_mask.any():
        metric = F.smooth_l1_loss(
            output.metrics[batch.metric_mask],
            batch.metric_targets[batch.metric_mask],
        )
    else:
        metric = _zero_like(output)

    masked_positions = batch.masked_action_targets.ne(-100)
    if masked_positions.any():
        masked = F.cross_entropy(
            output.action_logits.reshape(-1, output.action_logits.shape[-1]),
            batch.masked_action_targets.reshape(-1),
            ignore_index=-100,
        )
    else:
        masked = _zero_like(output)

    count = output.value.shape[0]
    row, column = torch.triu_indices(count, count, offset=1, device=output.value.device)
    comparable = batch.fitness_mask[row] & batch.fitness_mask[column]
    difference = batch.fitness[row] - batch.fitness[column]
    comparable &= difference.abs() > ranking_margin
    if comparable.any():
        sign = difference[comparable].sign()
        value_difference = output.value[row[comparable]] - output.value[column[comparable]]
        fitness_prediction = output.metrics[:, -1]
        fitness_difference = (
            fitness_prediction[row[comparable]] - fitness_prediction[column[comparable]]
        )
        ranking = (
            0.5
            * (
                F.softplus(-sign * value_difference)
                + F.softplus(-sign * fitness_difference)
            )
        ).mean()
    else:
        ranking = _zero_like(output)

    if preference_temperature <= 0:
        raise ValueError("preference_temperature must be positive")
    if preference_margin < 0:
        raise ValueError("preference_margin cannot be negative")
    masked_counts = masked_positions.sum(dim=1)
    preference_rows = batch.fitness_mask & masked_counts.gt(0)
    preference_comparable = preference_rows[row] & preference_rows[column]
    preference_difference = batch.fitness[row] - batch.fitness[column]
    preference_comparable &= preference_difference.abs() > preference_margin
    if preference_comparable.any():
        safe_targets = batch.masked_action_targets.clamp_min(0)
        target_log_probabilities = F.log_softmax(
            output.action_logits.float(), dim=-1
        ).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        target_log_probabilities = torch.where(
            masked_positions,
            target_log_probabilities,
            torch.zeros_like(target_log_probabilities),
        )
        policy_scores = target_log_probabilities.sum(dim=1) / masked_counts.clamp_min(1)
        preferred_sign = preference_difference[preference_comparable].sign()
        policy_difference = (
            policy_scores[row[preference_comparable]]
            - policy_scores[column[preference_comparable]]
        )
        preference = F.softplus(
            -preferred_sign * policy_difference / preference_temperature
        ).mean()
    else:
        preference = _zero_like(output)

    total = (
        metric_weight * metric
        + masked_weight * masked
        + ranking_weight * ranking
        + preference_weight * preference
    )
    return {
        "total": total,
        "metric": metric,
        "masked": masked,
        "ranking": ranking,
        "preference": preference,
    }
