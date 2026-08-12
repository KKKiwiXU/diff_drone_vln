"""
Hyperparameters and default configuration for differentiable-physics VLN.
"""
from dataclasses import dataclass, field


@dataclass
class DiffPhysVLNConfig:
    # ── Model ──
    depth_input_h: int = 12
    depth_input_w: int = 16
    depth_channels: int = 1
    hidden_dim: int = 192
    obs_dim: int = 4          # target_dx, target_dy, target_dist, margin
    action_dim: int = 2       # (v, omega)

    # ── Kinematics ──
    dt: float = 0.1           # integration timestep (seconds)
    robot_radius: float = 0.3 # metres
    max_linear_vel: float = 1.0
    max_angular_vel: float = 1.5

    # ── Training rollout ──
    rollout_steps: int = 150
    time_window: int = 30     # N for time-window average velocity

    # ── Temporal gradient decay ──
    grad_decay: float = 0.4

    # ── Loss coefficients ──
    coef_goal: float = 1.0
    coef_collision: float = 2.0
    coef_smoothness_v: float = 0.01
    coef_smoothness_w: float = 0.01
    collision_sharpness: float = 32.0

    # ── Optimiser ──
    lr: float = 1e-3
    num_iters: int = 50000
    batch_size: int = 64

    # ── Depth estimation (evaluation) ──
    depth_encoder: str = "vitl"
    depth_input_size: int = 518
    depth_checkpoint: str = ""

    # ── Dataset (evaluation) ──
    dataset_path: str = "/dataset_rc/baodt@xiaopeng.com/shenzhen31f_data/"
    result_json: str = "subrun_shenzhen31f_result_trimmed.json"
    frame_subsample: int = 5  # use every N-th frame
