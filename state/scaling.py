"""Fixed per-feature input scales for the networks (B9).

Every network input x is divided by a constant scale s set from the
feature's physical range, so that scaled inputs lie roughly in [-5, 5]:
x_scaled = x / s. There is no shift, so empty agent slots (all zeros) stay
exactly zero. The scales are registered as buffers in the networks, hence
saved in checkpoints, and the observation and xi themselves stay in physical
units (the rule-based policy reads TTC in seconds; the surrogate dynamics and
grad_xi U work in physical xi).

Ranges (after the B3/B9 caps): speeds 0-14 m/s, accelerations about +-8 m/s^2,
distances 0-100 m, sentinels d_occ = 200 m and d_pothole = 100 m, tau 0-20 s,
dtau +-20 s, TTC 0-10 s, t_cpa 0-3 s, angles +-pi.
"""

from __future__ import annotations

import math

import numpy as np

# One agent slot (observation and xi share the 22-feature layout)
AGENT_SCALE = [
    25.0, 25.0,      # dx, dy (m, ego frame)
    10.0, 10.0,      # dvx, dvy (m/s)
    math.pi,         # dpsi
    5.0, 3.0,        # v, a
    20.0, 25.0,      # d_cz, d_exit (m)
    5.0, 5.0,        # tau, dtau (s)
    1.0, 25.0, 2.5,  # t_cpa (s), d_cpa (m), TTC (s)
    1.0, 1.0, 1.0, 1.0,  # chi, pi_row, nu, sigma
    1.0, 1.0, 1.0,   # type one-hot
    1.0,             # mask
]

OBS_EGO_SCALE = [5.0, 3.0, 1.0, math.pi, 5.0, 1.0]  # v, a, psi_dot, psi, d_a, d_psi_dot
OBS_GEOM_SCALE = [
    15.0, 15.0, 25.0,  # d_stop, d_cz, d_exit
    1.0, 1.0, math.pi, # kappa, e_y, e_psi
    3.5,               # w_lane
    1.0, 1.0, 1.0,     # g_turn
    1.0, 1.0,          # rho
]
OBS_VIS_SCALE = [1.0, 1.0, 50.0, 10.0, 1.0, 2.0]  # alpha_cz, alpha_cross, d_occ, dt_seen, sigma_percep, n_occ
POTHOLE_SCALE = [25.0]

XI_EGO_SCALE = [5.0, 3.0, 1.0, 15.0, 15.0, 25.0, 1.0, 2.5]  # v, a, psi_dot, d_stop, d_cz, d_exit, kappa, TTC_min
XI_VIS_SCALE = [1.0, 1.0, 50.0, 10.0]  # alpha_cz, alpha_cross, d_occ, dt_seen


def obs_scale(obs_dim: int = 135) -> np.ndarray:
    """Scale vector for the policy observation (24 + 5 x 22 [+ 1 pothole])."""
    s = OBS_EGO_SCALE + OBS_GEOM_SCALE + OBS_VIS_SCALE + AGENT_SCALE * 5
    if obs_dim == len(s) + 1:
        s = s + POTHOLE_SCALE
    if obs_dim != len(s):
        # Unknown layout (e.g. a state ablation or intent features appended):
        # pad with 1.0 so unknown features pass through unchanged.
        s = (s + [1.0] * obs_dim)[:obs_dim]
    return np.asarray(s, dtype=np.float32)


def xi_scale(xi_dim: int = 79) -> np.ndarray:
    """Scale vector for the reduced PDE state xi (8 + 4 + 3 x 22 + 1)."""
    s = XI_EGO_SCALE + XI_VIS_SCALE + AGENT_SCALE * 3 + POTHOLE_SCALE
    if xi_dim != len(s):
        s = (s + [1.0] * xi_dim)[:xi_dim]
    return np.asarray(s, dtype=np.float32)
