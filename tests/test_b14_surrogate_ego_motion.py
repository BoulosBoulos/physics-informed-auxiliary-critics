"""B14: the surrogate's agent block responds to the ego's action."""

import torch

from models.pde.dynamics import BehavioralDynamics
from models.pde.state_builder import XI_DIM

S = 12  # first agent slot in xi
STOP, GO = 0, 3


def _xi_pedestrian_ahead():
    xi = torch.zeros(1, XI_DIM)
    xi[0, 0] = 5.0                      # ego 5 m/s
    xi[0, 4] = 20.0                     # ego d_cz
    xi[0, S + 0], xi[0, S + 2] = 12.0, -5.0  # stationary pedestrian 12 m ahead
    xi[0, S + 21] = 1.0
    return xi


def test_go_lowers_ttc_stop_raises_it():
    dyn = BehavioralDynamics()
    xi = _xi_pedestrian_ahead()
    go, stop = dyn.one_step(xi, GO), dyn.one_step(xi, STOP)
    assert float(go[0, S + 13]) < float(stop[0, S + 13])
    assert float(go[0, 7]) < float(stop[0, 7])  # TTC_min
    # worked example: GO 1.825 s, STOP 2.117 s
    assert abs(float(go[0, S + 13]) - 1.825) < 1e-3
    assert abs(float(stop[0, S + 13]) - 2.117) < 1e-3


def test_relative_velocity_absorbs_ego_speed_change():
    dyn = BehavioralDynamics()
    xi = _xi_pedestrian_ahead()
    for a in (STOP, GO):
        nxt = dyn.one_step(xi, a)
        dv_e = float(nxt[0, 0] - xi[0, 0])
        assert abs(float(nxt[0, S + 2]) - (-5.0 - dv_e)) < 1e-5
        # the agent's own world velocity (dvx + v_ego) is unchanged
        assert abs(float(nxt[0, S + 2] + nxt[0, 0]) - float(xi[0, S + 2] + xi[0, 0])) < 1e-5


def test_v1_mode_is_action_blind():
    dyn = BehavioralDynamics(rel_motion="none")
    xi = _xi_pedestrian_ahead()
    assert float(dyn.one_step(xi, GO)[0, S + 13]) == float(dyn.one_step(xi, STOP)[0, S + 13])


def test_default_mode():
    assert BehavioralDynamics().rel_motion == "translate"
