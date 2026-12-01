"""Caps for time-like features (B9, B16): one definition, numpy and torch.

tau   = d_cz / max(v, V_MIN_TAU), clipped to [0, TAU_MAX] s
dtau  = tau_agent - tau_ego, clipped to [-TAU_MAX, TAU_MAX] s
TTC   is capped at 10 s by state/ttc.py.

Used by state/builder.py (observation), models/pde/dynamics.py (surrogate)
and models/pde/collocation.py (collocation points), so the environment and
the surrogate agree.
"""

from __future__ import annotations

import numpy as np

TAU_MAX = 20.0   # s
V_MIN_TAU = 0.1  # m/s: below this an agent counts as stopped for tau


def tau_np(d_cz: float, v: float) -> float:
    return float(np.clip(max(d_cz, 0.0) / max(v, V_MIN_TAU), 0.0, TAU_MAX))


def dtau_np(tau_agent: float, tau_ego: float) -> float:
    return float(np.clip(tau_agent - tau_ego, -TAU_MAX, TAU_MAX))


def tau_torch(d_cz, v):
    import torch

    return torch.clamp(torch.clamp(d_cz, min=0.0) / torch.clamp(v, min=V_MIN_TAU), 0.0, TAU_MAX)


def dtau_torch(tau_agent, tau_ego):
    import torch

    return torch.clamp(tau_agent - tau_ego, -TAU_MAX, TAU_MAX)
