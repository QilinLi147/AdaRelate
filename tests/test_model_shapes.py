from __future__ import annotations

import inspect

import torch

from adarelate.model import AdaRelate, STOP


def _input(batch=3):
    return torch.randn(batch, 62, 10, 5, generator=torch.Generator().manual_seed(41))


def test_model_output_shapes_and_finite_values():
    model = AdaRelate().eval()
    with torch.no_grad():
        output = model(_input(), forced_budget=6, minimum_actions=6)
    assert output.prefix_logits.shape == (3, 7, 3)
    assert output.actions.shape == (3, 6)
    assert output.candidate_masks.shape == (3, 6, model.candidate_count)
    assert torch.isfinite(output.prefix_logits).all()


def test_overview_has_no_deep_expert_calls():
    model = AdaRelate().eval()
    with torch.no_grad():
        output = model(_input(), variant="overview", forced_budget=0)
    assert output.region_expert_calls == 0
    assert output.channel_expert_calls == 0
    assert output.relation_expert_calls == 0
    assert torch.all(output.action_types == STOP)


def test_geometry_is_complete_and_nonempty():
    model = AdaRelate()
    assert model.region_membership.shape == (8, 62)
    assert torch.all(model.region_membership.sum(dim=0) == 1)
    assert torch.all(model.region_membership.sum(dim=1) > 0)


def test_forward_does_not_accept_labels():
    parameters = inspect.signature(AdaRelate.forward).parameters
    assert "labels" not in parameters and "y" not in parameters
