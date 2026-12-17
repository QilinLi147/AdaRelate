from __future__ import annotations

import pytest
import torch

from adarelate.model import AdaRelate, adaptive_objective


def _input():
    return torch.randn(2, 62, 10, 5, generator=torch.Generator().manual_seed(19))


def test_teacher_is_training_only():
    model = AdaRelate().eval()
    with pytest.raises(RuntimeError):
        model(_input(), include_teacher=True, forced_budget=6, minimum_actions=6)


def test_inference_has_zero_teacher_calls():
    model = AdaRelate().eval()
    with torch.no_grad():
        output = model(_input(), forced_budget=6, minimum_actions=6)
    assert output.teacher_logits is None
    assert output.teacher_region_calls == 0
    assert output.teacher_channel_calls == 0


def test_no_teacher_variant_disables_teacher_losses():
    model = AdaRelate().train()
    output = model(_input(), variant="adaptive_no_teacher", include_teacher=True,
                   warmup=True, forced_budget=6, minimum_actions=6)
    _, parts = adaptive_objective(output, torch.tensor([0, 1]), teacher_weight=0.0,
                                  distillation_weight=0.0, enable_policy=False)
    assert output.teacher_logits is None
    assert parts["teacher"].item() == 0.0
    assert parts["distillation"].item() == 0.0
