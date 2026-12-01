"""B15: the surrogate and collocation leave empty agent slots exactly zero."""

import torch

from models.pde.collocation import sample_collocation
from models.pde.dynamics import BehavioralDynamics
from models.pde.state_builder import N_AGENT_FEAT, XI_DIM

SLOTS = [slice(12 + k * N_AGENT_FEAT, 12 + (k + 1) * N_AGENT_FEAT) for k in range(3)]


def _batch():
    """Row 0: agent in slot 0 only. Row 1: agents in slots 0 and 1. Slot 2 empty everywhere."""
    xi = torch.zeros(2, XI_DIM)
    xi[:, 0], xi[:, 4], xi[:, 7] = 4.0, 15.0, 10.0
    for row, slots in ((0, [0]), (1, [0, 1])):
        for k in slots:
            s = 12 + k * N_AGENT_FEAT
            xi[row, s + 0], xi[row, s + 1], xi[row, s + 2], xi[row, s + 5] = 15.0 + 5 * k, 3.0, -6.0, 2.0
            xi[row, s + 7], xi[row, s + 21] = 10.0, 1.0
    return xi


def test_surrogate_keeps_empty_slots_zero():
    xi = _batch()
    dyn = BehavioralDynamics()
    for a in range(5):
        nxt = dyn.one_step(xi, a)
        assert torch.all(nxt[0, SLOTS[1]] == 0)  # empty in row 0, filled in row 1
        assert torch.all(nxt[:, SLOTS[2]] == 0)
        assert torch.isfinite(nxt).all()
        assert not torch.equal(nxt[1, SLOTS[1]], xi[1, SLOTS[1]])  # the real agent moved
        assert float(nxt[:, 7].min()) >= 0.0  # TTC_min from real agents only


def test_collocation_keeps_empty_slots_zero():
    xi = _batch().repeat(200, 1)
    colloc = sample_collocation(xi, ratio_real=0.5, seed=0)
    empty = colloc[:, SLOTS[1].start + 21] < 0.5
    assert empty.any()
    assert torch.all(colloc[empty][:, SLOTS[1]] == 0)
    assert torch.all(colloc[:, SLOTS[2]] == 0)
    assert torch.isfinite(colloc).all()
