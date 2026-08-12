"""
Physics-driven loss functions for differentiable-physics VLN.

Four core losses, inspired by and adapted from DiffPhysDrone:

1. **GoalGuidanceLoss** – Time-window-averaged velocity vs. desired velocity.
2. **CollisionLoss**    – Exponential penalty when robot nears obstacles.
3. **SmoothnessLoss**   – Quadratic penalty on consecutive control changes.
4. **SpeedLoss**        – Penalise low speed when far from goal.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════
#  Goal Guidance Loss (with time-window average)
# ═══════════════════════════════════════════════════════════════════════

class GoalGuidanceLoss(nn.Module):
    r"""Computes the Smooth-L1 error between the robot's *time-window-
    averaged* velocity vector and the desired velocity toward the goal.

    Following the DiffPhysDrone paper, the average is taken over the most
    recent *N* steps instead of the instantaneous velocity.  This allows
    the robot to make large local detours for obstacle avoidance without
    being excessively penalised.

    .. math::
        \bar{\mathbf{v}}_k = \frac{1}{N}\sum_{i=k-N+1}^{k}\mathbf{v}_i
        \\
        \mathcal{L}_\text{goal} =
            \text{SmoothL1}\!\bigl(
                \|\bar{\mathbf{v}}_k - \mathbf{v}^*_k\|_2,\; 0
            \bigr)

    Parameters
    ----------
    window : int
        Number of timesteps *N* for the sliding average.
    """

    def __init__(self, window: int = 30):
        super().__init__()
        self.window = window

    def forward(
        self,
        velocity_history: torch.Tensor,
        target_velocity_history: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        velocity_history        : (T, B, 2) – actual 2-D velocity [vx, vy].
        target_velocity_history : (T, B, 2) – desired velocity vectors.

        Returns
        -------
        Scalar loss.
        """
        N = self.window
        cum = velocity_history.cumsum(dim=0)            # (T, B, 2)
        avg = (cum[N:] - cum[:-N]) / N                  # (T-N, B, 2)
        target = target_velocity_history[1 : 1 + avg.shape[0]]

        delta = torch.norm(avg - target, p=2, dim=-1)   # (T-N, B)
        return F.smooth_l1_loss(delta, torch.zeros_like(delta))


# ═══════════════════════════════════════════════════════════════════════
#  Collision Loss
# ═══════════════════════════════════════════════════════════════════════

class CollisionLoss(nn.Module):
    r"""Differentiable collision penalty based on the distance from the
    robot's swept volume to the nearest obstacle.

    Two complementary terms (mirroring the DiffPhysDrone design):

    * **Barrier** (quadratic clearance): gentle repulsion while
      *d > 0* but close.
    * **Penetration** (softplus): steep penalty when *d ≤ 0*.

    The distance *d_k* is measured from the robot centre to the nearest
    obstacle minus the robot body radius :math:`r_q`.

    .. math::
        \mathcal{L}_\text{barrier} =
            \mathbb{E}\bigl[\,(1 - d_k)_+^2 \bigr]
        \\
        \mathcal{L}_\text{penetrate} =
            \mathbb{E}\bigl[\,\text{softplus}(-\beta\, d_k)\bigr]

    Parameters
    ----------
    sharpness : float
        Coefficient β inside softplus.
    """

    def __init__(self, sharpness: float = 4.0, collision_safe_margin: float = 0.35):
        super().__init__()
        self.sharpness = sharpness
        self.collision_safe_margin = collision_safe_margin

    def forward(self, obstacle_distances: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        obstacle_distances : (T, B) – min signed distance from robot
            boundary sample points to nearest obstacle.  Negative means
            penetration.

        Returns
        -------
        Scalar loss (sum of barrier + penetration).
        """
        d = obstacle_distances
        barrier = F.relu(self.collision_safe_margin - d.abs()).pow(2).mean()
        penetration = F.softplus(-self.sharpness * d).mean()
        return barrier + penetration


# ═══════════════════════════════════════════════════════════════════════
#  Smoothness Loss
# ═══════════════════════════════════════════════════════════════════════

class SmoothnessLoss(nn.Module):
    r"""Penalises high-frequency oscillations in the control signal.

    .. math::
        \mathcal{L}_\text{smooth} =
            \alpha_v \,\sum_k (v_k - v_{k+1})^2
          + \alpha_\omega \,\sum_k (\omega_k - \omega_{k+1})^2

    Parameters
    ----------
    coef_v : float
        Weight for linear-velocity jitter.
    coef_w : float
        Weight for angular-velocity jitter.
    """

    def __init__(self, coef_v: float = 0.01, coef_w: float = 0.01):
        super().__init__()
        self.coef_v = coef_v
        self.coef_w = coef_w

    def forward(
        self,
        v_seq: torch.Tensor,
        w_seq: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        v_seq : (T, B, 1) – linear velocity sequence.
        w_seq : (T, B, 1) – angular velocity sequence.

        Returns
        -------
        Scalar loss.
        """
        dv = v_seq.diff(dim=0)
        dw = w_seq.diff(dim=0)
        return self.coef_v * dv.pow(2).mean() + self.coef_w * dw.pow(2).mean()


# ═══════════════════════════════════════════════════════════════════════
#  Speed Maintenance Loss
# ═══════════════════════════════════════════════════════════════════════

class SpeedLoss(nn.Module):
    r"""Penalise the robot for moving too slowly when it is still far
    from the goal.

    For each timestep the expected speed is
    :math:`\min(\text{dist}_k,\, v_\max)`.  The loss is the MSE between
    the actual speed :math:`|v_k|` and the expected speed.

    This prevents the network from collapsing to :math:`v \approx 0` as
    a local minimum.

    Parameters
    ----------
    max_speed : float
        Maximum desired speed (same as ``max_v``).
    """

    def __init__(self, max_speed: float = 1.0):
        super().__init__()
        self.max_speed = max_speed

    def forward(
        self,
        v_seq: torch.Tensor,
        goal_distances: torch.Tensor,
        heading_alignment: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        v_seq              : (T, B, 1) – linear velocity.
        goal_distances     : (T, B)    – Euclidean distance to goal.
        heading_alignment  : (T, B) or None – cos(angle to goal) in robot
            frame, ∈ [-1, 1].  When provided, desired speed is scaled by
            max(alignment, 0) so the robot is not penalised for slowing
            down when it needs to turn toward the goal first.

        Returns
        -------
        Scalar loss.
        """
        desired_speed = goal_distances.clamp(max=self.max_speed)  # (T, B)
        if heading_alignment is not None:
            desired_speed = desired_speed * heading_alignment.clamp(min=0.0)
        actual_speed = v_seq[:, :, 0].abs()                       # (T, B)
        return F.mse_loss(actual_speed, desired_speed)


# ═══════════════════════════════════════════════════════════════════════
#  Goal Position Loss (penalise distance-to-goal, stronger at later steps)
# ═══════════════════════════════════════════════════════════════════════

class GoalPositionLoss(nn.Module):
    r"""Directly penalise Euclidean distance to goal with a linearly
    increasing weight over the rollout horizon.

    .. math::
        \mathcal{L}_\text{pos} =
            \frac{1}{T} \sum_{k=1}^{T} w_k \cdot d_k^{\text{goal}}

    where :math:`w_k` ramps from ``min_weight`` at :math:`k{=}1` to 1.0
    at :math:`k{=}T`.  This gives the robot freedom to detour early but
    demands convergence towards the end of the episode.

    Parameters
    ----------
    min_weight : float
        Weight applied to the first timestep (default 0.1).
    """

    def __init__(self, min_weight: float = 0.1):
        super().__init__()
        self.min_weight = min_weight

    def forward(self, goal_distances: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        goal_distances : (T, B) – distance to goal at each step.

        Returns
        -------
        Scalar loss.
        """
        T = goal_distances.shape[0]
        weights = torch.linspace(
            self.min_weight, 1.0, T,
            device=goal_distances.device,
        ).unsqueeze(1)  # (T, 1)
        return (weights * goal_distances).mean()


# ═══════════════════════════════════════════════════════════════════════
#  Stopping Loss (decelerate & stop near goal)
# ═══════════════════════════════════════════════════════════════════════

class StoppingLoss(nn.Module):
    r"""Penalise non-zero speed when the robot is within a threshold
    distance of the goal.

    .. math::
        \mathcal{L}_\text{stop} =
            \frac{1}{|\mathcal{S}|}
            \sum_{k \in \mathcal{S}} |v_k|^2
        \qquad
        \mathcal{S} = \{k : d_k^{\text{goal}} < r_{\text{stop}}\}

    Parameters
    ----------
    stop_radius : float
        Distance threshold (metres) within which the robot should stop.
    """

    def __init__(self, stop_radius: float = 0.5):
        super().__init__()
        self.stop_radius = stop_radius

    def forward(
        self,
        v_seq: torch.Tensor,
        w_seq: torch.Tensor,
        goal_distances: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        v_seq          : (T, B, 1)
        w_seq          : (T, B, 1)
        goal_distances : (T, B)

        Returns
        -------
        Scalar loss.
        """
        near_goal = goal_distances < self.stop_radius      # (T, B)
        if not near_goal.any():
            return goal_distances.new_tensor(0.0)
        speed_sq = v_seq[:, :, 0].pow(2)                   # (T, B)
        omega_sq = w_seq[:, :, 0].pow(2)
        return (speed_sq[near_goal] + omega_sq[near_goal]).mean()


# ═══════════════════════════════════════════════════════════════════════
#  Composite Loss
# ═══════════════════════════════════════════════════════════════════════

class DiffPhysVLNLoss(nn.Module):
    """Weighted combination of all loss terms.

    Parameters
    ----------
    coef_goal : float
    coef_collision : float
    coef_speed : float
    coef_goal_pos : float
    coef_stop : float
    coef_smooth_v : float
    coef_smooth_w : float
    window : int
    collision_sharpness : float
    max_speed : float
    stop_radius : float
    """

    def __init__(
        self,
        coef_goal: float = 1.0,
        coef_collision: float = 2.0,
        coef_speed: float = 0.5,
        coef_goal_pos: float = 0.5,
        coef_stop: float = 1.0,
        coef_smooth_v: float = 0.01,
        coef_smooth_w: float = 0.01,
        window: int = 30,
        collision_sharpness: float = 4.0,
        collision_safe_margin: float = 0.35,
        max_speed: float = 1.0,
        stop_radius: float = 0.5,
    ):
        super().__init__()
        self.coef_goal = coef_goal
        self.coef_collision = coef_collision
        self.coef_speed = coef_speed
        self.coef_goal_pos = coef_goal_pos
        self.coef_stop = coef_stop

        self.goal_loss = GoalGuidanceLoss(window=window)
        self.collision_loss = CollisionLoss(
            sharpness=collision_sharpness,
            collision_safe_margin=collision_safe_margin
        )
        self.smoothness_loss = SmoothnessLoss(coef_v=coef_smooth_v, coef_w=coef_smooth_w)
        self.speed_loss = SpeedLoss(max_speed=max_speed)
        self.goal_pos_loss = GoalPositionLoss()
        self.stopping_loss = StoppingLoss(stop_radius=stop_radius)

    def forward(
        self,
        velocity_history: torch.Tensor,
        target_velocity_history: torch.Tensor,
        obstacle_distances: torch.Tensor,
        v_seq: torch.Tensor,
        w_seq: torch.Tensor,
        goal_distances: torch.Tensor,
        heading_alignment: torch.Tensor | None = None,
    ) -> "dict[str, torch.Tensor]":
        """
        Parameters
        ----------
        goal_distances    : (T, B) – distance from robot to goal at each step.
        heading_alignment : (T, B) or None – cos(angle to goal), passed to
            SpeedLoss so the robot can slow down for large turns.

        Returns
        -------
        dict with keys ``"total"``, ``"goal"``, ``"collision"``,
        ``"smooth"``, ``"speed"``, ``"goal_pos"``, ``"stop"``.
        """
        l_goal = self.goal_loss(velocity_history, target_velocity_history)
        l_coll = self.collision_loss(obstacle_distances)
        l_smooth = self.smoothness_loss(v_seq, w_seq)
        l_speed = self.speed_loss(v_seq, goal_distances, heading_alignment)
        l_goal_pos = self.goal_pos_loss(goal_distances)
        l_stop = self.stopping_loss(v_seq, w_seq, goal_distances)

        total = (
            self.coef_goal * l_goal
            + self.coef_collision * l_coll
            + self.coef_speed * l_speed
            + self.coef_goal_pos * l_goal_pos
            + self.coef_stop * l_stop
            + l_smooth
        )
        return {
            "total": total,
            "goal": l_goal,
            "collision": l_coll,
            "smooth": l_smooth,
            "speed": l_speed,
            "goal_pos": l_goal_pos,
            "stop": l_stop,
        }
