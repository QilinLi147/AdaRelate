from __future__ import annotations

import torch

from adarelate.model import AdaRelate, REGION, CHANNEL, RELATION, STOP


def _output(batch=5):
    model = AdaRelate().eval()
    value = torch.randn(batch, 62, 10, 5, generator=torch.Generator().manual_seed(73))
    with torch.no_grad():
        return model, model(value, forced_budget=6, minimum_actions=6)


def test_actions_obey_graph_dependencies():
    model, output = _output()
    for actions, types in zip(output.actions.tolist(), output.action_types.tolist()):
        opened = set()
        for action, action_type in zip(actions, types):
            if action_type == REGION:
                opened.add(action)
            elif action_type == CHANNEL:
                assert int(model.channel_region[action - model.regions]) in opened
            elif action_type == RELATION:
                pair = model.region_pairs[action - model.regions - model.channels]
                assert int(pair[0]) in opened and int(pair[1]) in opened
            else:
                assert action_type == STOP


def test_selected_action_is_legal_at_every_step():
    _, output = _output()
    legal = output.candidate_masks.gather(2, output.actions.unsqueeze(-1)).squeeze(-1)
    assert legal.all()


def test_action_type_matches_global_action_range():
    model, output = _output()
    action, kind = output.actions, output.action_types
    assert torch.all(action[kind == REGION] < model.regions)
    assert torch.all((action[kind == CHANNEL] >= model.regions) & (action[kind == CHANNEL] < model.regions + model.channels))
    assert torch.all((action[kind == RELATION] >= model.regions + model.channels) & (action[kind == RELATION] < model.stop_index))
