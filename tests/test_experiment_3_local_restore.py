from types import SimpleNamespace

import pytest
import torch

from scripts import experiment_3 as e3


def test_local_restore_only_changes_graft_hidden_after_freeze():
    state = torch.ones(1, 16, 5, 5)
    frozen = (torch.tensor([[2, 3]]), torch.zeros(12, 1))
    cfg = SimpleNamespace(fire_rate=0.5)
    model = lambda state, **kwargs: state.clone()
    early = e3.advance(model, state, state, "persistent", cfg, frozen, 300, 300, 0.1)
    assert torch.equal(early[0, 4:, 2, 3], torch.zeros(12))
    result = e3.advance(model, state, state, "persistent", cfg, frozen, 301, 300, 0.1)
    expected = state.clone()
    expected[0, 4:, 2, 3] = 0.9
    torch.testing.assert_close(result, expected)
    free = e3.advance(model, state, state, "persistent", cfg, frozen, 301, 300)
    assert torch.equal(free, state)


@pytest.mark.parametrize("wound", ["insertion_tail", "head"])
def test_local_restore_adds_condition_without_replacing_original(wound):
    plans = {wound: {"donor": "tail"}}
    original = e3.build_conditions(plans, "persistent", 0.0)
    extended = e3.build_conditions(plans, "persistent", 0.1)
    assert extended[:2] == original
    assert extended[2].reference == "donor_local"
    assert e3.build_conditions(plans, "growing_restore", 0.1) == e3.build_conditions(
        plans, "growing_restore"
    )
