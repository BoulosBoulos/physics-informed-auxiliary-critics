"""B17 (CREEP), B18 (hard clamp), B19 (TTC_min over the tracked slots)."""

import numpy as np
import torch

from models.pde.dynamics import BehavioralDynamics
from models.pde.state_builder import N_AGENT_FEAT, XI_DIM, ReducedPDEState

CREEP = 1


def _env_creep(v, dt=0.1):
    """The env's CREEP update (env/sumo_env.py _apply_action)."""
    return min(1.0, v + 0.5 * dt) if v < 1.0 else max(1.0, v - 1.0 * dt)


def test_creep_matches_env():
    dyn = BehavioralDynamics()
    for v in (0.0, 0.5, 0.97, 1.0, 1.03, 2.0, 6.0):
        xi = torch.zeros(1, XI_DIM)
        xi[0, 0] = v
        assert abs(float(dyn.one_step(xi, CREEP)[0, 0]) - _env_creep(v)) < 1e-5, v


def test_distances_never_negative():
    dyn = BehavioralDynamics()
    xi = torch.zeros(1, XI_DIM)
    xi[0, 0], xi[0, 3], xi[0, 4], xi[0, 5] = 10.0, 0.2, 0.2, 0.2
    nxt = dyn.one_step(xi, 3)
    assert float(nxt[0, 3]) == 0.0 and float(nxt[0, 4]) == 0.0 and float(nxt[0, 5]) == 0.0


def test_ttc_min_from_tracked_slots():
    f_agents = np.zeros((5, N_AGENT_FEAT), dtype=np.float32)
    f_agents[0, 13], f_agents[0, 21] = 6.0, 1.0
    f_agents[1, 13], f_agents[1, 21] = 4.0, 1.0
    f_agents[3, 13], f_agents[3, 21] = 1.0, 1.0  # fourth slot: not in xi
    built = {"s_ego": np.zeros(6), "s_geom": np.zeros(12), "s_vis": np.zeros(6),
             "f_agents": f_agents, "raw_obs": {}}
    xi = ReducedPDEState().build(built, {"ttc_min": 1.0})
    assert xi[7] == 4.0
    built["f_agents"] = np.zeros((5, N_AGENT_FEAT), dtype=np.float32)
    assert ReducedPDEState().build(built, {"ttc_min": 1.0})[7] == 10.0
