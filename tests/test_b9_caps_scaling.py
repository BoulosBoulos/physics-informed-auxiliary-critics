"""B9/B16: time-like features are capped; network inputs are scaled to about [-5, 5]."""

import os
import shutil

import numpy as np
import pytest
import torch

from state.caps import TAU_MAX, dtau_np, dtau_torch, tau_np, tau_torch
from state.scaling import obs_scale, xi_scale

AG0, AG = 24, 22          # observation: first agent slot, slot width
XI_AG0 = 12               # xi: first agent slot
TAU, DTAU, TTC, MASK = 9, 10, 13, 21


def test_tau_caps():
    assert tau_np(10.0, 0.0) == TAU_MAX          # stopped agent: was ~1e7
    assert tau_np(10.0, 2.0) == 5.0
    assert tau_np(-1.0, 2.0) == 0.0
    assert dtau_np(TAU_MAX, 0.0) == TAU_MAX
    assert dtau_np(0.0, TAU_MAX) == -TAU_MAX
    d = torch.tensor([10.0, 10.0, -1.0, 300.0])
    v = torch.tensor([0.0, 2.0, 2.0, 1.0])
    assert torch.allclose(tau_torch(d, v), torch.tensor([tau_np(a, b) for a, b in zip(d.tolist(), v.tolist())]))
    assert torch.allclose(dtau_torch(torch.tensor([20.0]), torch.tensor([0.0])), torch.tensor([20.0]))


def test_scale_vectors():
    assert obs_scale(135).shape == (135,) and xi_scale(79).shape == (79,)
    assert np.all(obs_scale(135) > 0) and np.all(xi_scale(79) > 0)
    # unknown layouts pass extra features through unchanged
    assert obs_scale(140)[-1] == 1.0


def test_surrogate_dtau_bounded_for_stopped_ego():
    """B16: for a stopped ego, GO vs STOP no longer moves dtau by ~1e7."""
    from models.pde.dynamics import BehavioralDynamics
    from models.pde.state_builder import XI_DIM

    xi = torch.zeros(1, XI_DIM)
    xi[0, 4] = 8.0                          # ego d_cz, ego stopped (v = 0)
    s = XI_AG0
    xi[0, s + 0], xi[0, s + 5], xi[0, s + 7], xi[0, s + MASK] = 15.0, 4.0, 12.0, 1.0
    dyn = BehavioralDynamics()
    go, stop = dyn.one_step(xi, 3), dyn.one_step(xi, 0)
    for nxt in (go, stop):
        assert torch.isfinite(nxt).all()
        assert 0.0 <= float(nxt[0, s + TAU]) <= TAU_MAX
        assert abs(float(nxt[0, s + DTAU])) <= TAU_MAX
    assert abs(float(go[0, s + DTAU] - stop[0, s + DTAU])) <= 2 * TAU_MAX
    assert float((go - xi).abs().max()) < 50.0


@pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)
@pytest.mark.parametrize("scenario, maneuver", [("1b", "stem_right"), ("4", "stem_left"), ("2_dense", "right_left")])
def test_observations_and_xi_bounded(scenario, maneuver):
    from env.sumo_env import SumoEnv
    from models.pde.state_builder import ReducedPDEState
    from models.rule_based_policy import RuleBasedTTCPolicy

    pol, xb = RuleBasedTTCPolicy(), ReducedPDEState()
    so, sx = obs_scale(135), xi_scale(79)
    env = SumoEnv(scenario_name=scenario, ego_maneuver=maneuver, seed=29)
    obs_max, xi_max, steps = 0.0, 0.0, 0
    try:
        for _ in range(4):
            obs, info = env.reset()
            while True:
                obs, _, term, trunc, info = env.step(pol.get_action(obs)[0])
                xi = xb.build(info["built"], info)
                for vec, n_slots, base in ((obs, 5, AG0), (xi, 3, XI_AG0)):
                    assert np.all(np.isfinite(vec))
                    for k in range(n_slots):
                        b = base + k * AG
                        assert 0.0 <= vec[b + TAU] <= TAU_MAX
                        assert -TAU_MAX <= vec[b + DTAU] <= TAU_MAX
                        assert 0.0 <= vec[b + TTC] <= 10.0
                obs_max = max(obs_max, float(np.abs(obs / so).max()))
                xi_max = max(xi_max, float(np.abs(xi / sx).max()))
                steps += 1
                if term or trunc:
                    break
    finally:
        env.close()
    assert steps > 50
    assert obs_max <= 5.0, obs_max
    assert xi_max <= 5.0, xi_max
