#!/usr/bin/env python3
"""
Evaluation script for differentiable-physics VLN.

Pipeline
--------
1. Load the trained ``PolicyNetwork`` checkpoint.
2. Load DepthAnythingV2 as the monocular depth estimator (replaces
   real depth camera).
3. Iterate over the shenzhen31f test dataset:
   a. For each frame window, run DepthAnythingV2 to get a relative
      depth map.
   b. Downsample the depth map to the policy's input resolution
      (1 × 12 × 16).
   c. Feed depth + goal observation into the policy → predict (v, ω).
   d. Integrate predicted controls through the differentiable
      kinematics to produce a predicted trajectory.
   e. Compare predicted trajectory against the ground-truth trace.
4. Report ATE (Absolute Trajectory Error), relative heading error,
   collision proximity statistics, and success rate.

Usage
-----
.. code-block:: bash

    python diff_phys_vln/evaluate.py \\
        --policy-ckpt checkpoints_diffphys/policy_final.pth \\
        --depth-encoder vitl \\
        --depth-ckpt /path/to/depth_anything_v2_vitl.pth \\
        --dataset-path /dataset_rc/baodt@xiaopeng.com/shenzhen31f_data/ \\
        --output-dir eval_results_diffphys
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Ensure project root is importable
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# DepthAnythingV2 lives in a sibling repo
DEPTH_ANYTHING_ROOT = Path("/workspace/xuqw1@xiaopeng.com/code/Depth-Anything-V2")
sys.path.insert(0, str(DEPTH_ANYTHING_ROOT))

from diff_phys_vln.model import PolicyNetwork
from diff_phys_vln.kinematics import DifferentiableDiffDrive
from diff_phys_vln.dataset import Shenzhen31FDataset


# ═══════════════════════════════════════════════════════════════════════
#  DepthAnythingV2 wrapper
# ═══════════════════════════════════════════════════════════════════════

DEPTH_MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


def load_depth_model(encoder: str, checkpoint: str, device: torch.device):
    """Instantiate and load a DepthAnythingV2 model."""
    from depth_anything_v2.dpt import DepthAnythingV2

    cfg = DEPTH_MODEL_CONFIGS[encoder]
    model = DepthAnythingV2(**cfg)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model = model.to(device).eval()
    return model


def depth_to_policy_input(
    depth_map: np.ndarray,
    target_h: int = 12,
    target_w: int = 16,
) -> torch.Tensor:
    """Convert a full-res relative depth map into the (1, 1, 12, 16) tensor
    expected by the policy network.

    Steps:
      1. Invert (closer ↔ larger) and normalise to [0, 1].
      2. Bilinear-resize to 48 × 64 then max-pool by 4 → 12 × 16.
    """
    d = depth_map.astype(np.float32)
    d_max = d.max() + 1e-6
    d_inv = 1.0 - d / d_max  # invert: closer objects → higher value
    t = torch.from_numpy(d_inv).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    t = F.interpolate(t, size=(48, 64), mode="bilinear", align_corners=False)
    t = F.max_pool2d(t, kernel_size=4, stride=4)  # → (1, 1, 12, 16)
    return t


# ═══════════════════════════════════════════════════════════════════════
#  Metric helpers
# ═══════════════════════════════════════════════════════════════════════

def compute_ate(pred: np.ndarray, gt: np.ndarray) -> float:
    """Absolute Trajectory Error (ATE) – mean L2 over matched poses."""
    return float(np.linalg.norm(pred[:, :2] - gt[:, :2], axis=-1).mean())


def compute_heading_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean absolute heading error (radians)."""
    diff = pred[:, 2] - gt[:, 2]
    diff = (diff + math.pi) % (2 * math.pi) - math.pi
    return float(np.abs(diff).mean())


def compute_fde(pred: np.ndarray, gt: np.ndarray) -> float:
    """Final Displacement Error – L2 at the last timestep."""
    return float(np.linalg.norm(pred[-1, :2] - gt[-1, :2]))


# ═══════════════════════════════════════════════════════════════════════
#  Main evaluation
# ═══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Diff-Phys VLN policy")
    p.add_argument("--policy-ckpt", type=str, required=True,
                   help="Path to trained PolicyNetwork checkpoint.")
    p.add_argument("--depth-encoder", type=str, default="vitl",
                   choices=list(DEPTH_MODEL_CONFIGS.keys()))
    p.add_argument("--depth-ckpt", type=str, required=True,
                   help="Path to DepthAnythingV2 weights (.pth).")
    p.add_argument("--depth-input-size", type=int, default=518)
    p.add_argument("--dataset-path", type=str,
                   default="/dataset_rc/baodt@xiaopeng.com/shenzhen31f_data/")
    p.add_argument("--result-json", type=str,
                   default="subrun_shenzhen31f_result_trimmed.json")
    p.add_argument("--seq-len", type=int, default=50)
    p.add_argument("--stride", type=int, default=25)
    p.add_argument("--subsample", type=int, default=5)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--grad-decay", type=float, default=0.4)
    p.add_argument("--robot-radius", type=float, default=0.3)
    p.add_argument("--output-dir", type=str, default="eval_results_diffphys")
    p.add_argument("--vis", action="store_true", help="Save BEV visualisations.")
    return p.parse_args()


@torch.no_grad()
def evaluate_single_window(
    policy: PolicyNetwork,
    kinematics: DifferentiableDiffDrive,
    depth_model,
    sample: dict,
    device: torch.device,
    depth_input_size: int = 518,
) -> dict:
    """Run policy on one window and return metrics + trajectories."""
    images = sample["images"]      # (S, H, W, 3) uint8 BGR
    poses = sample["poses"]        # (S, 3) [x, y, yaw]
    dts = sample["dts"]            # (S,)
    targets = sample["targets"]    # (S, 2)
    S = images.shape[0]

    gt_traj = poses.copy()

    # Predicted trajectory: start from GT first pose
    pred_poses = [poses[0].copy()]
    state = torch.tensor(poses[0:1], dtype=torch.float32, device=device)  # (1, 3)
    h = None

    for t in range(S):
        # ── Depth estimation ──
        raw_bgr = images[t]
        depth_map = depth_model.infer_image(raw_bgr, depth_input_size)

        depth_tensor = depth_to_policy_input(depth_map).to(device)  # (1,1,12,16)

        # ── Observation ──
        goal_global = torch.tensor(
            targets[t][None, :], dtype=torch.float32, device=device
        )  # (1, 2)  relative to current GT – use as approximate goal offset
        dx_g = goal_global[:, 0]
        dy_g = goal_global[:, 1]
        theta = state[:, 2]
        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        dx_local = cos_t * dx_g + sin_t * dy_g
        dy_local = -sin_t * dx_g + cos_t * dy_g
        dist = torch.sqrt(dx_local ** 2 + dy_local ** 2 + 1e-8)
        margin = torch.full((1,), 0.15, device=device)
        obs = torch.stack([dx_local, dy_local, dist, margin], dim=-1)  # (1, 4)

        # ── Policy forward ──
        v_k, w_k, h = policy(depth_tensor, obs, h)

        # ── Kinematic integration ──
        dt_val = float(dts[t]) if dts[t] > 0 else 0.1
        next_state = torch.zeros_like(state)
        next_state[:, 2] = state[:, 2] + w_k[:, 0] * dt_val
        next_state[:, 0] = state[:, 0] + v_k[:, 0] * torch.cos(state[:, 2]) * dt_val
        next_state[:, 1] = state[:, 1] + v_k[:, 0] * torch.sin(state[:, 2]) * dt_val
        state = next_state

        pred_poses.append(state[0].cpu().numpy().copy())

    pred_traj = np.array(pred_poses[1:])  # (S, 3) – drop initial duplicated pose

    ate = compute_ate(pred_traj, gt_traj)
    heading_err = compute_heading_error(pred_traj, gt_traj)
    fde = compute_fde(pred_traj, gt_traj)

    return {
        "ate": ate,
        "heading_error": heading_err,
        "fde": fde,
        "gt_traj": gt_traj,
        "pred_traj": pred_traj,
    }


def draw_bev(gt: np.ndarray, pred: np.ndarray, size: int = 400) -> np.ndarray:
    """Simple BEV visualisation of GT (green) vs predicted (red) trajectories."""
    all_pts = np.concatenate([gt[:, :2], pred[:, :2]], axis=0)
    mn = all_pts.min(axis=0) - 0.5
    mx = all_pts.max(axis=0) + 0.5
    rng = (mx - mn).max()

    def to_px(xy):
        return (((xy - mn) / rng) * (size - 20) + 10).astype(np.int32)

    canvas = np.ones((size, size, 3), dtype=np.uint8) * 255
    gt_px = to_px(gt[:, :2])
    pr_px = to_px(pred[:, :2])
    for i in range(len(gt_px) - 1):
        cv2.line(canvas, tuple(gt_px[i]), tuple(gt_px[i + 1]), (0, 180, 0), 2)
    for i in range(len(pr_px) - 1):
        cv2.line(canvas, tuple(pr_px[i]), tuple(pr_px[i + 1]), (0, 0, 220), 2)
    cv2.circle(canvas, tuple(gt_px[0]), 5, (0, 0, 0), -1)
    cv2.circle(canvas, tuple(gt_px[-1]), 5, (0, 255, 0), -1)
    cv2.circle(canvas, tuple(pr_px[-1]), 5, (0, 0, 255), -1)
    return canvas


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load policy ──
    policy = PolicyNetwork(
        dim_obs=4, hidden_dim=192, max_v=args.max_v, max_w=args.max_w
    ).to(device).eval()
    ckpt = torch.load(args.policy_ckpt, map_location=device)
    policy.load_state_dict(ckpt["policy"])
    print(f"Loaded policy from {args.policy_ckpt}")

    # ── Load DepthAnythingV2 ──
    print(f"Loading DepthAnythingV2 ({args.depth_encoder}) …")
    depth_model = load_depth_model(args.depth_encoder, args.depth_ckpt, device)
    print("  ✓ Depth model ready.")

    # ── Kinematics (eval-only, no grad decay needed) ──
    kinematics = DifferentiableDiffDrive(grad_decay=1.0).to(device)

    # ── Dataset ──
    dataset = Shenzhen31FDataset(
        dataset_path=args.dataset_path,
        result_json=args.result_json,
        seq_len=args.seq_len,
        stride=args.stride,
        subsample=args.subsample,
    )
    print(f"Dataset: {len(dataset)} windows  "
          f"({dataset.num_frames} subsampled frames)")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Evaluate ──
    results = []
    for idx in tqdm(range(len(dataset)), desc="Evaluating", ncols=90):
        sample = dataset[idx]
        metrics = evaluate_single_window(
            policy, kinematics, depth_model, sample, device,
            depth_input_size=args.depth_input_size,
        )
        results.append({
            "window_idx": idx,
            "ate": metrics["ate"],
            "heading_error_rad": metrics["heading_error"],
            "fde": metrics["fde"],
        })

        if args.vis:
            bev = draw_bev(metrics["gt_traj"], metrics["pred_traj"])
            cv2.imwrite(str(out_dir / f"bev_{idx:04d}.png"), bev)

    # ── Aggregate ──
    ates = [r["ate"] for r in results]
    fdes = [r["fde"] for r in results]
    hes = [r["heading_error_rad"] for r in results]

    summary = {
        "num_windows": len(results),
        "ate_mean": float(np.mean(ates)),
        "ate_std": float(np.std(ates)),
        "fde_mean": float(np.mean(fdes)),
        "fde_std": float(np.std(fdes)),
        "heading_error_mean_deg": float(np.degrees(np.mean(hes))),
        "heading_error_std_deg": float(np.degrees(np.std(hes))),
    }

    print("\n" + "=" * 60)
    print("  Evaluation Summary")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:30s} : {v:.4f}")
    print("=" * 60)

    with open(out_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "eval_details.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
