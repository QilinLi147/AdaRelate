from __future__ import annotations

import torch

from adarelate.model import AdaRelate, REGION, CHANNEL, RELATION


def test_call_counts_equal_selected_action_counts():
    model = AdaRelate().eval()
    value = torch.randn(6, 62, 10, 5, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        output = model(value, forced_budget=6, minimum_actions=6)
    assert output.region_expert_calls == int((output.action_types == REGION).sum())
    assert output.channel_expert_calls == int((output.action_types == CHANNEL).sum())
    assert output.relation_expert_calls == int((output.action_types == RELATION).sum())


def test_no_relation_control_has_zero_relation_calls():
    model = AdaRelate().eval()
    value = torch.randn(2, 62, 10, 5, generator=torch.Generator().manual_seed(12))
    with torch.no_grad():
        output = model(value, variant="no_relation", forced_budget=6, minimum_actions=6)
    assert output.relation_expert_calls == 0
    assert not torch.any(output.action_types == RELATION)


def test_forced_action_replay_is_exact():
    model = AdaRelate().eval()
    value = torch.randn(2, 62, 10, 5, generator=torch.Generator().manual_seed(13))
    with torch.no_grad():
        original = model(value, forced_budget=6, minimum_actions=6)
        replay = model.forward_with_forced_actions(value, original.actions, minimum_actions=6)
    assert torch.equal(original.prefix_logits, replay.prefix_logits)
    assert torch.equal(original.action_types, replay.action_types)
