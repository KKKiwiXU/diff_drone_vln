"""
Differentiable 2-D kinematics for a differential-drive / Ackermann ground
robot, plus the temporal-gradient-decay mechanism from DiffPhysDrone.

All operations are pure-PyTorch tensor ops so that loss gradients flow back
through the kinematic integrator via BPTT.
"""

import math
import torch
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════
#  Temporal Gradient Decay – custom autograd primitive
# ═══════════════════════════════════════════════════════════════════════

class _GradDecayFn(torch.autograd.Function):
    """Identity in the forward pass; scales gradient by *alpha* in backward.

    This is the core trick from the DiffPhysDrone paper: when performing
    BPTT across many timesteps, the gradient propagated to earlier states
    is exponentially decayed, which:
      1. Prevents gradient explosion over long horizons.
      2. Biases the policy towards reacting to *nearby* obstacles
         (short-term safety) rather than long-range planning that the
         lightweight policy cannot reliably execute.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.alpha, None


class TemporalGradientDecay(torch.nn.Module):
    """Wrap ``_GradDecayFn`` so it can be used as a regular nn.Module.

    Parameters
    ----------
    base_decay : float
        Decay constant γ (0 < γ < 1).  The per-step factor is γ^{Δt}.
    """

    def __init__(self, base_decay: float = 0.4):
        super().__init__()
        self.base_decay = base_decay

    def forward(self, x: torch.Tensor, dt: float) -> torch.Tensor:
        alpha = self.base_decay ** dt
        return _GradDecayFn.apply(x, alpha)


# ═══════════════════════════════════════════════════════════════════════
#  Differentiable 2-D Kinematics Integrator
# ═══════════════════════════════════════════════════════════════════════

class DifferentiableDiffDrive(torch.nn.Module):
    r"""One-step kinematic integrator for a 2-D mobile robot.

    Given policy outputs :math:`(v_k, \omega_k)` and current state
    :math:`(x_k, y_k, \theta_k)`, computes the next state:

    .. math::
        \theta_{k+1} &= \theta_k + \omega_k \, \Delta t  \\
        x_{k+1}      &= x_k + v_k \cos(\theta_k) \, \Delta t  \\
        y_{k+1}      &= y_k + v_k \sin(\theta_k) \, \Delta t

    Temporal gradient decay is applied to :math:`(x, y, \theta)` during
    backpropagation (identity forward, scaled gradient backward).

    Parameters
    ----------
    grad_decay : float
        Base decay factor γ for temporal gradient decay.
    """

    def __init__(self, grad_decay: float = 0.4):
        super().__init__()
        self.g_decay = TemporalGradientDecay(grad_decay)

    def forward(
        self,
        state: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Integrate one step.

        Parameters
        ----------
        state : (B, 3) – [x, y, θ]
        v     : (B, 1) – linear velocity
        w     : (B, 1) – angular velocity
        dt    : float  – timestep (seconds)

        Returns
        -------
        next_state : (B, 3) – [x_{k+1}, y_{k+1}, θ_{k+1}]
        """
        x = state[:, 0:1]
        y = state[:, 1:2]
        theta = state[:, 2:3]

        # Apply temporal gradient decay to current state before integration.
        x = self.g_decay(x, dt)
        y = self.g_decay(y, dt)
        theta = self.g_decay(theta, dt)

        theta_next = theta + w * dt
        x_next = x + v * torch.cos(theta) * dt
        y_next = y + v * torch.sin(theta) * dt

        return torch.cat([x_next, y_next, theta_next], dim=-1)

    # ------------------------------------------------------------------
    def rollout(
        self,
        init_state: torch.Tensor,
        velocities: torch.Tensor,
        ang_velocities: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Integrate a full sequence of T steps.

        Parameters
        ----------
        init_state     : (B, 3)
        velocities     : (T, B, 1)
        ang_velocities : (T, B, 1)
        dt             : float

        Returns
        -------
        states : (T+1, B, 3)  – includes the initial state at index 0.
        """
        states = [init_state]
        s = init_state
        T = velocities.shape[0]
        for t in range(T):
            s = self.forward(s, velocities[t], ang_velocities[t], dt)
            states.append(s)
        return torch.stack(states, dim=0)
