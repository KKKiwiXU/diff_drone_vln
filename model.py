"""
PolicyNetwork for ground-robot VLN with differentiable physics.

Architecture mirrors the DiffPhysDrone ``Model`` but adapts it for a 2-D
differential-drive / Ackermann robot:

    depth_image ─► CNN stem ─► 192-d feature
                                  ↕  (add)
    obs_vector  ─► Linear   ─► 192-d feature
                                  │
                               GRUCell
                                  │
                              LeakyReLU
                                  │
                               Linear ─► (v_k, ω_k)
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNetwork(nn.Module):
    """End-to-end policy: depth + goal → (linear_vel, angular_vel).

    Parameters
    ----------
    dim_obs : int
        Dimension of the non-visual observation vector (e.g. relative target
        position in robot frame, distance, margin).
    hidden_dim : int
        Hidden dimension shared by image projection, obs projection, and GRU.
    max_v : float
        Hard clamp on output linear velocity (m/s).
    max_w : float
        Hard clamp on output angular velocity (rad/s).
    """

    def __init__(
        self,
        dim_obs: int = 4,
        hidden_dim: int = 192,
        max_v: float = 1.0,
        max_w: float = 1.5,
    ) -> None:
        super().__init__()

        # ── Visual encoder (1-ch depth → hidden_dim) ──
        # Input assumed to be 1 × 12 × 16 after max-pool / resize.
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=2, stride=2, bias=False),   # → 32×6×8
            nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, kernel_size=3, bias=False),            # → 64×4×6
            nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, kernel_size=3, bias=False),           # → 128×2×4
            nn.LeakyReLU(0.05),
            nn.Flatten(),
            nn.Linear(128 * 2 * 4, hidden_dim, bias=False),
        )

        # ── Observation projection ──
        self.obs_proj = nn.Linear(dim_obs, hidden_dim)
        self.obs_proj.weight.data.mul_(0.5)

        # ── Temporal backbone ──
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # ── Action head ──
        self.fc = nn.Linear(hidden_dim, 2, bias=False)
        self.fc.weight.data.mul_(0.01)

        self.act_fn = nn.LeakyReLU(0.05)
        self.max_v = max_v
        self.max_w = max_w

    # ------------------------------------------------------------------
    def forward(
        self,
        depth: torch.Tensor,
        obs: torch.Tensor,
        hx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        depth : (B, 1, 12, 16)  – normalised depth feature map.
        obs   : (B, dim_obs)    – non-visual observation vector.
        hx    : (B, hidden_dim) – GRU hidden state (None on first step).

        Returns
        -------
        v_k   : (B, 1) – linear velocity command.
        w_k   : (B, 1) – angular velocity command.
        hx    : (B, hidden_dim) – updated GRU hidden state.
        """
        img_feat = self.stem(depth)                     # (B, hidden_dim)
        fused = self.act_fn(img_feat + self.obs_proj(obs))
        hx = self.gru(fused, hx)
        raw = self.fc(self.act_fn(hx))                  # (B, 2)

        v_k = F.softplus(raw[:, 0:1]).clamp(max=1.0) * self.max_v  # [0, max_v]
        w_k = torch.tanh(raw[:, 1:2]) * self.max_w               # [-max_w, max_w]
        return v_k, w_k, hx
