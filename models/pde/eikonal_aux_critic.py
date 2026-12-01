"""Eikonal auxiliary critic network for eikonal-constrained residual method."""

from __future__ import annotations
import torch
import torch.nn as nn
from models.pde.state_builder import XI_DIM
from state.scaling import xi_scale


class EikonalAuxCritic(nn.Module):
    """MLP auxiliary critic for Eikonal-constrained method.

    Same architecture as HJBAuxCritic. The difference is in the residual
    computation (||grad U||^2 - c(xi)^2), handled in the agent class.
    """

    def __init__(self, in_dim: int = XI_DIM, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer("xi_scale", torch.as_tensor(xi_scale(in_dim)))

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        """Compute U(xi). Returns (batch,) scalar values."""
        return self.net(xi / self.xi_scale).squeeze(-1)  # B9: scaled input, physical xi outside
