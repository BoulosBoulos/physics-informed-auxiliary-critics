"""E5: the Eikonal slowness is in steps per metre, the unit of T (macro-steps)."""

import torch
import torch.nn as nn

from models.pde.dynamics import BehavioralDynamics
from models.pde.residuals import _compute_v_eff_and_c_sq, eikonal_residual_toa
from models.pde.state_builder import XI_DIM

S = 12  # first agent slot in xi


def _xi():
    xi = torch.zeros(2, XI_DIM)
    xi[:, 0] = torch.tensor([5.0, 2.0])     # ego speed (m/s)
    xi[:, 4] = 20.0                          # ego d_cz (m)
    xi[:, 8] = 1.0                           # conflict-zone visibility
    xi[0, S + 0], xi[0, S + 2] = 12.0, -5.0  # state 0: pedestrian 12 m ahead
    xi[0, S + 21] = 1.0
    return xi


class _Linear(nn.Module):
    """T(xi) = w . xi, so grad T = w everywhere."""

    def __init__(self, w):
        super().__init__()
        self.w = nn.Parameter(w.clone())

    def forward(self, xi):
        return xi @ self.w


def test_c_is_in_steps_per_metre():
    dyn = BehavioralDynamics()
    assert dyn.dt == 0.1
    xi = _xi()
    v_eff, c_sq_s_per_m = _compute_v_eff_and_c_sq(xi, dyn, v_min=0.5, ttc_thr=3.0)
    w = torch.zeros(XI_DIM)
    w[4] = 1.0                                       # ||grad T||^2 = 1
    rho = eikonal_residual_toa(_Linear(w), xi, dyn)
    c_sq_steps = 1.0 / (v_eff * dyn.dt) ** 2
    assert torch.allclose(rho, 1.0 - c_sq_steps, rtol=1e-5)
    # 100x the pre-E5 value (1/v_eff^2, s^2/m^2)
    assert torch.allclose(c_sq_steps, 100.0 * c_sq_s_per_m, rtol=1e-5)


def test_exact_solution_has_zero_residual():
    dyn = BehavioralDynamics()
    xi = _xi()[1:]                                   # one state, so one w fits it
    v_eff, _ = _compute_v_eff_and_c_sq(xi, dyn, v_min=0.5, ttc_thr=3.0)
    w = torch.zeros(XI_DIM)
    w[4] = float(1.0 / (v_eff[0] * dyn.dt))          # steps per metre along d_cz
    rho = eikonal_residual_toa(_Linear(w), xi, dyn)
    assert abs(float(rho.detach()[0])) < 1e-3 * float(w[4]) ** 2


def test_scale_matches_anchors():
    # 50 m at 5 m/s is 10 s = 100 macro-steps: the T scale of the anchors
    # (0 at success, T_max = 600 at collision) and of the grounding targets.
    v, d, dt = 5.0, 50.0, 0.1
    assert abs(d / (v * dt) - 100.0) < 1e-9          # with E5
    assert abs(d / v - 10.0) < 1e-9                  # before E5: 10x short
