"""Time to collision (B3): one definition, in numpy and torch versions.

TTC is the first time t >= 0 at which the relative position, moving with the
current relative velocity, enters a disc of radius d_safe around the ego:

    smallest t >= 0 with ||dp + dv * t|| = d_safe

- 0 if the agent is already within d_safe;
- t_cap if it never enters the disc (it misses, the pair is not closing, or
  the relative velocity is ~0).

dp is the agent's position minus the ego's, dv the agent's velocity minus the
ego's, in any common frame (the result does not depend on the frame).
Callers: state/builder.py (observation), env/sumo_env.py (_compute_ttc_min:
risk reward, xi), models/pde/dynamics.py and models/pde/collocation.py (xi).
"""

from __future__ import annotations

import math

D_SAFE = 2.0   # m, the same 2 m radius the v1 code used
T_CAP = 10.0   # s, also the v1 "no agent" value of ttc_min
_A_MIN = 1e-9  # (m/s)^2: relative speeds below ~3e-5 m/s count as "not moving"


def ttc_np(dx: float, dy: float, dvx: float, dvy: float,
           d_safe: float = D_SAFE, t_cap: float = T_CAP) -> float:
    """Scalar TTC; see the module docstring."""
    c = dx * dx + dy * dy - d_safe * d_safe
    if c <= 0.0:
        return 0.0
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (dx * dvx + dy * dvy)
    if a < _A_MIN or b >= 0.0:  # not moving relative to each other, or not closing
        return t_cap
    disc = b * b - 4.0 * a * c
    if disc < 0.0:  # closest approach stays outside the disc
        return t_cap
    t = (-b - math.sqrt(disc)) / (2.0 * a)  # first entry; > 0 because c > 0 and b < 0
    return float(min(max(t, 0.0), t_cap))


def ttc_torch(dx, dy, dvx, dvy, d_safe: float = D_SAFE, t_cap: float = T_CAP):
    """Batched TTC for torch tensors of equal shape; same definition as ttc_np."""
    import torch

    c = dx * dx + dy * dy - d_safe * d_safe
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (dx * dvx + dy * dvy)
    disc = b * b - 4.0 * a * c
    hits = (a >= _A_MIN) & (b < 0.0) & (disc >= 0.0)
    safe_a = torch.where(hits, a, torch.ones_like(a))
    t = (-b - torch.sqrt(torch.clamp(disc, min=0.0))) / (2.0 * safe_a)
    t = torch.where(hits, t.clamp(0.0, t_cap), torch.full_like(t, t_cap))
    return torch.where(c <= 0.0, torch.zeros_like(t), t)
