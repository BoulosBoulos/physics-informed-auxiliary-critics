"""Behavioral local dynamics: mode-conditioned one-step update for PDE state xi.

Each discrete action (STOP=0, CREEP=1, YIELD=2, GO=3, ABORT=4) maps to a
nominal longitudinal acceleration. The dynamics propagate ego kinematics,
path distances, agent relative positions, and derived conflict metrics.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
import math

from state.ttc import ttc_torch
from state.caps import tau_torch, dtau_torch
from models.pde.state_builder import (
    XI_DIM, N_AGENT_FEAT, N_AGENTS_PDE,
    IDX_V, IDX_A, IDX_PSI_DOT, IDX_D_STOP, IDX_D_CZ, IDX_D_EXIT,
    IDX_KAPPA, IDX_TTC_MIN, IDX_POTHOLE,
)

def _smooth_clamp_nonneg(x: torch.Tensor, eps: float = 0.1) -> torch.Tensor:
    """Clamp at 0 (B18: now a hard clamp).

    v1 used 0.5 (x + sqrt(x^2 + eps^2)) - eps/2, which tends to -eps/2 for large
    negative x, so distances could go negative. The surrogate never needs
    gradients (U is differentiated only with respect to its input at xi), so a
    hard clamp is exact. The name is kept for the existing call sites.
    """
    return torch.clamp(x, min=0.0)


NOMINAL_ACCEL = {
    0: "stop",
    1: "creep",
    2: "yield",
    3: "go",
    4: "abort",
}


class BehavioralDynamics:
    """Differentiable one-step dynamics for the reduced PDE state."""

    def __init__(self, dt: float = 0.1, a_brake: float = 5.0, a_abort: float = 8.0,
                 a_go: float = 2.0, v_creep: float = 1.0, v_max: float = 13.89,
                 L: float = 2.5, eps: float = 1e-6, d_safe: float = 2.0,
                 t_h: float = 3.0, rel_motion: str = "translate"):
        self.dt = dt
        self.a_brake = a_brake
        self.a_abort = a_abort
        self.a_go = a_go
        self.v_creep = v_creep
        self.v_max = v_max
        self.L = L
        self.eps = eps
        self.d_safe = d_safe
        self.t_h = t_h
        # B14: how the ego's own motion enters the agents' relative state.
        #   "none":             v1 behaviour (relative velocity frozen; action-blind)
        #   "translate":        the ego's speed change enters the relative velocity
        #                       and position (agents keep their own velocity)
        #   "translate_rotate": as "translate", and the ego frame also rotates by
        #                       psi_dot * dt
        # Default "translate": measured 1 s position error against SUMO (rule-based
        # episodes, six core cells; tools/validation/fa_error.py), median (mean) m,
        # vehicles / pedestrians / motorcycles: none 1.37 (3.04) / 0.72 (1.82) /
        # 1.71 (2.04); translate 1.29 (2.91) / 0.11 (1.41) / 1.86 (2.12);
        # translate_rotate 1.29 (3.06) / 0.11 (1.56) / 1.86 (2.12). Rotation did
        # not help, so it is not used.
        if rel_motion not in ("none", "translate", "translate_rotate"):
            raise ValueError(f"unknown rel_motion {rel_motion!r}")
        self.rel_motion = rel_motion

    def _nominal_accel(self, v: torch.Tensor, action: int) -> torch.Tensor:
        if action == 0:    # STOP
            return torch.full_like(v, -self.a_brake)
        elif action == 1:  # CREEP (B17: as in the env, toward v_creep at +0.5 / -1.0 m/s^2,
            #                 without overshooting it within the step)
            return torch.clamp((self.v_creep - v) / self.dt, -1.0, 0.5)
        elif action == 2:  # YIELD
            return torch.full_like(v, -0.5)
        elif action == 3:  # GO
            return torch.full_like(v, self.a_go)
        else:              # ABORT
            return torch.full_like(v, -self.a_abort)

    def one_step(self, xi: torch.Tensor, action: int) -> torch.Tensor:
        """Propagate xi by one timestep under the given action.

        Args:
            xi: (batch, XI_DIM) or (XI_DIM,) tensor
            action: int in {0,1,2,3,4}
        Returns:
            xi_next: same shape as xi
        """
        squeeze = xi.dim() == 1
        if squeeze:
            xi = xi.unsqueeze(0)
        B = xi.shape[0]
        xi_next = xi.clone()

        v = xi[:, IDX_V]
        a_nom = self._nominal_accel(v, action)
        v_new = torch.clamp(v + a_nom * self.dt, min=0.0, max=self.v_max)
        delta_s = 0.5 * (v + v_new) * self.dt

        xi_next[:, IDX_V] = v_new
        xi_next[:, IDX_A] = a_nom
        xi_next[:, IDX_D_STOP] = _smooth_clamp_nonneg(xi[:, IDX_D_STOP] - delta_s)
        xi_next[:, IDX_D_CZ] = _smooth_clamp_nonneg(xi[:, IDX_D_CZ] - delta_s)
        xi_next[:, IDX_D_EXIT] = _smooth_clamp_nonneg(xi[:, IDX_D_EXIT] - delta_s)

        kappa = xi[:, IDX_KAPPA]
        delta_nom = torch.atan(self.L * kappa)
        psi_dot_new = (v_new / self.L) * torch.tan(delta_nom.clamp(-0.5, 0.5))
        xi_next[:, IDX_PSI_DOT] = psi_dot_new

        xi_next[:, IDX_POTHOLE] = _smooth_clamp_nonneg(xi[:, IDX_POTHOLE] - delta_s)

        ttc_min_new = torch.full((B,), 10.0, device=xi.device, dtype=xi.dtype)
        for ag_idx in range(N_AGENTS_PDE):
            start = 12 + ag_idx * N_AGENT_FEAT
            mask = xi[:, start + 21]
            if mask.sum() < 0.5:
                continue

            dx = xi[:, start + 0]
            dy = xi[:, start + 1]
            dvx = xi[:, start + 2]
            dvy = xi[:, start + 3]
            v_i = xi[:, start + 5]
            d_cz_i = xi[:, start + 7]
            d_exit_i = xi[:, start + 8]

            if self.rel_motion == "none":
                dx_new = dx + dvx * self.dt
                dy_new = dy + dvy * self.dt
            else:
                # B14: in the ego frame (x forward) the ego's speed change dv_e
                # passes one-for-one into the relative velocity; the position
                # moves with the step-average relative velocity. Agents keep
                # their own (world) velocity.
                dv_e = v_new - v
                dx_new = dx + (dvx - 0.5 * dv_e) * self.dt
                dy_new = dy + dvy * self.dt
                agent_vx = dvx + v                 # agent velocity, old ego frame
                dvx = dvx - dv_e
                if self.rel_motion == "translate_rotate":
                    # the new ego frame is the old one turned by psi_dot * dt:
                    # rotate positions and the agent's velocity by -psi_dot * dt
                    th = -xi[:, IDX_PSI_DOT] * self.dt
                    c, s_ = torch.cos(th), torch.sin(th)
                    dx_new, dy_new = c * dx_new - s_ * dy_new, s_ * dx_new + c * dy_new
                    avx, avy = c * agent_vx - s_ * dvy, s_ * agent_vx + c * dvy
                    dvx, dvy = avx - v_new, avy
                xi_next[:, start + 2] = dvx
                xi_next[:, start + 3] = dvy
            d_cz_i_new = _smooth_clamp_nonneg(d_cz_i - v_i * self.dt)
            d_exit_i_new = _smooth_clamp_nonneg(d_exit_i - v_i * self.dt)

            xi_next[:, start + 0] = dx_new
            xi_next[:, start + 1] = dy_new
            xi_next[:, start + 7] = d_cz_i_new
            xi_next[:, start + 8] = d_exit_i_new

            # B9/B16: same caps as the observation
            tau_e = tau_torch(xi_next[:, IDX_D_CZ], v_new)
            tau_i = tau_torch(d_cz_i_new, v_i)
            xi_next[:, start + 9] = tau_i
            xi_next[:, start + 10] = dtau_torch(tau_i, tau_e)

            dv_sq = dvx ** 2 + dvy ** 2 + self.eps
            t_cpa = torch.clamp(-(dx_new * dvx + dy_new * dvy) / dv_sq, 0.0, self.t_h)
            px_cpa = dx_new + t_cpa * dvx
            py_cpa = dy_new + t_cpa * dvy
            d_cpa = torch.sqrt(px_cpa ** 2 + py_cpa ** 2 + self.eps)
            ttc_i = ttc_torch(dx_new, dy_new, dvx, dvy, d_safe=self.d_safe)  # B3

            xi_next[:, start + 11] = t_cpa
            xi_next[:, start + 12] = d_cpa
            xi_next[:, start + 13] = ttc_i

            ttc_min_new = torch.where(
                (mask > 0.5) & (ttc_i < ttc_min_new),
                ttc_i, ttc_min_new
            )

            # B15: only rows where this slot holds an agent are updated; empty
            # slots keep their values (all zeros). v1 tested the mask for the
            # whole batch, so empty slots got d_cpa = 0.001 and TTC = -48.75.
            sl = slice(start, start + N_AGENT_FEAT)
            xi_next[:, sl] = torch.where((mask > 0.5).unsqueeze(1), xi_next[:, sl], xi[:, sl])

        xi_next[:, IDX_TTC_MIN] = ttc_min_new

        if squeeze:
            xi_next = xi_next.squeeze(0)
        return xi_next

    def drift(self, xi: torch.Tensor, action: int) -> torch.Tensor:
        """Compute drift f_a(xi) = (F_a(xi) - xi) / dt."""
        return (self.one_step(xi, action) - xi) / self.dt

    def all_action_drifts(self, xi: torch.Tensor) -> dict[int, torch.Tensor]:
        """Compute drifts for all 5 actions."""
        return {a: self.drift(xi, a) for a in range(5)}

    def all_action_next_states(self, xi: torch.Tensor) -> dict[int, torch.Tensor]:
        """Compute next states for all 5 actions."""
        return {a: self.one_step(xi, a) for a in range(5)}


def compute_one_step_toa_advantages(
    T_net,
    xi: torch.Tensor,
    dynamics: BehavioralDynamics,
    detach: bool = True,
) -> torch.Tensor:
    """Phase 3F-A: compute Eikonal one-step advantages A_eik(s, a) for all 5 actions.

    Returns a tensor of shape (B, 5) with

        A_eik(s, a) = T(s) - T(f_a(s))

    where T_net is the time-of-arrival critic and f_a is the dynamics one-step
    transition for action a. Higher A_eik means action a saves more time.
    See ``verification/phase3F_A_math_derivation.md`` §4 for the derivation.

    Args:
        T_net: time-of-arrival critic (R^79 -> R)
        xi: current states, shape (B, 79)
        dynamics: BehavioralDynamics instance
        detach: if True (default), compute under torch.no_grad() so that
            gradients of any downstream loss are NOT propagated into T_net.
            This is mandatory for L_distill: see math derivation §6.3.
            Set detach=False only for diagnostic logging where T_net's
            parameters should remain in the autograd graph (rare).

    Returns:
        A_eik: tensor of shape (B, 5) with one row per state, one column per action.
    """
    if detach:
        with torch.no_grad():
            T_curr = T_net(xi)
            if T_curr.dim() > 1:
                T_curr = T_curr.squeeze(-1)
            advantages = []
            for a in range(5):
                xi_next = dynamics.one_step(xi, a)
                T_next = T_net(xi_next)
                if T_next.dim() > 1:
                    T_next = T_next.squeeze(-1)
                advantages.append(T_curr - T_next)
            return torch.stack(advantages, dim=-1)
    else:
        T_curr = T_net(xi)
        if T_curr.dim() > 1:
            T_curr = T_curr.squeeze(-1)
        advantages = []
        for a in range(5):
            xi_next = dynamics.one_step(xi, a)
            T_next = T_net(xi_next)
            if T_next.dim() > 1:
                T_next = T_next.squeeze(-1)
            advantages.append(T_curr - T_next)
        return torch.stack(advantages, dim=-1)
