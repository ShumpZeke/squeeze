import torch

from squeeze.meta_optimizer.model import (
    MetaOptimizerModel,
    MultiTaskBatch,
    compute_multitask_loss,
)


def test_schedule_transformer_emits_policy_metrics_and_value() -> None:
    model = MetaOptimizerModel(
        vocab_size=6,
        max_nodes=4,
        metric_count=4,
        d_model=32,
        nhead=4,
        encoder_layers=2,
        dim_feedforward=64,
        dropout=0.0,
    )
    action_ids = torch.tensor([[2, 3, 4, 5], [5, 4, 3, 2]])

    output = model(action_ids)

    assert output.action_logits.shape == (2, 4, 6)
    assert output.metrics.shape == (2, 4)
    assert output.value.shape == (2,)


def test_multitask_loss_masks_missing_metrics_and_combines_pairwise_ranking() -> None:
    torch.manual_seed(4)
    model = MetaOptimizerModel(
        vocab_size=6,
        max_nodes=4,
        metric_count=4,
        d_model=32,
        nhead=4,
        encoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
    )
    action_ids = torch.tensor([[1, 3, 4, 5], [5, 1, 3, 2], [2, 3, 1, 5]])
    output = model(action_ids)
    batch = MultiTaskBatch(
        action_ids=action_ids,
        masked_action_targets=torch.tensor(
            [[2, -100, -100, -100], [-100, 4, -100, -100], [-100, -100, 4, -100]]
        ),
        metric_targets=torch.tensor(
            [[0.0, 0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.8], [0.2, 0.3, 0.4, 0.5]]
        ),
        metric_mask=torch.tensor(
            [[True, True, True, True], [True, True, False, True], [True, True, True, True]]
        ),
        fitness=torch.tensor([0.3, 0.8, 0.5]),
        fitness_mask=torch.tensor([True, True, True]),
    )

    losses = compute_multitask_loss(
        output,
        batch,
        metric_weight=1.0,
        masked_weight=0.5,
        ranking_weight=0.25,
        ranking_margin=0.0,
    )

    assert set(losses) == {"total", "metric", "masked", "ranking", "preference"}
    assert all(torch.isfinite(loss) for loss in losses.values())
    assert torch.allclose(
        losses["total"],
        losses["metric"] + 0.5 * losses["masked"] + 0.25 * losses["ranking"],
    )
    losses["total"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_ranking_loss_updates_the_deployed_fitness_metric_head() -> None:
    torch.manual_seed(5)
    model = MetaOptimizerModel(
        vocab_size=6,
        max_nodes=4,
        metric_count=4,
        d_model=32,
        nhead=4,
        encoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
    )
    action_ids = torch.tensor([[2, 3, 4, 5], [5, 4, 3, 2]])
    output = model(action_ids)
    batch = MultiTaskBatch(
        action_ids=action_ids,
        masked_action_targets=torch.full((2, 4), -100),
        metric_targets=torch.zeros((2, 4)),
        metric_mask=torch.zeros((2, 4), dtype=torch.bool),
        fitness=torch.tensor([0.0, 1.0]),
        fitness_mask=torch.tensor([True, True]),
    )

    losses = compute_multitask_loss(
        output,
        batch,
        metric_weight=0.0,
        masked_weight=0.0,
        ranking_weight=1.0,
        ranking_margin=0.0,
    )
    losses["total"].backward()

    metric_gradient = model.metric_head[-1].weight.grad
    assert metric_gradient is not None
    assert metric_gradient[-1].abs().sum() > 0


def test_preference_loss_updates_policy_head_from_real_fitness_ordering() -> None:
    torch.manual_seed(6)
    model = MetaOptimizerModel(
        vocab_size=6,
        max_nodes=4,
        metric_count=4,
        d_model=32,
        nhead=4,
        encoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
    )
    action_ids = torch.tensor([[1, 3, 4, 5], [1, 4, 3, 2], [1, 5, 2, 3]])
    output = model(action_ids)
    batch = MultiTaskBatch(
        action_ids=action_ids,
        masked_action_targets=torch.tensor(
            [[2, -100, -100, -100], [5, -100, -100, -100], [4, -100, -100, -100]]
        ),
        metric_targets=torch.zeros((3, 4)),
        metric_mask=torch.zeros((3, 4), dtype=torch.bool),
        fitness=torch.tensor([1.0, 0.5, 0.0]),
        fitness_mask=torch.tensor([True, True, False]),
    )

    losses = compute_multitask_loss(
        output,
        batch,
        metric_weight=0.0,
        masked_weight=0.0,
        ranking_weight=0.0,
        ranking_margin=0.0,
        preference_weight=1.0,
        preference_margin=0.0,
        preference_temperature=1.0,
    )
    losses["total"].backward()

    assert losses["preference"] > 0
    assert model.action_head.weight.grad is not None
    assert model.action_head.weight.grad.abs().sum() > 0
