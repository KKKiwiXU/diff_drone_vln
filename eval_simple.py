#!/usr/bin/env python3
"""
Closed-loop evaluation using the SAME simple 2-D environment as training.

This script reuses SimpleNavEnv (with random geometric obstacles) so the
policy is tested in exactly the distribution it was trained on.  It produces
per-episode BEV plots, a depth-scan video, and aggregate statistics.

Usage:
    python eval_simple.py
    python eval_simple.py --num-episodes 20 --checkpoint path/to/policy.pth
"""

import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diff_phys_vln.model import PolicyNetwork
from diff_phys_vln.sim_env import SimpleNavEnv


def parse_args():
    p = argparse.ArgumentParser("Diff-Phys VLN – Simple Env Evaluation")
    p.add_argument("--checkpoint",
                   default="checkpoints_diffphys/policy_005000.pth")
    p.add_argument("--output-dir", default="eval_simple_output")
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--arena-size", type=float, default=10.0)
    p.add_argument("--robot-radius", type=float, default=0.3)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--goal-tolerance", type=float, default=0.5)
    p.add_argument("--camera-height", type=float, default=0.5)
    p.add_argument("--h-fov", type=float, default=None,
                   help="Horizontal FOV in radians (default: 2*atan(1.8) ≈ 122°)")
    p.add_argument("--v-fov", type=float, default=None,
                   help="Vertical FOV in radians (default: 2*atan(1.35) ≈ 107°)")
    p.add_argument("--obstacle-height", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu",
                   help="cpu recommended (sm_120 not supported by PyTorch)")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════
#  BEV drawing (reuses logic from visualize.py)
# ══════════════════════════════════════════════════════════════════════

def draw_bev(ax, circles, rectangles, capsules, triangles,
             arena_size, robot_radius, trajectory, goal,
             title=""):
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    a = arena_size
    ax.plot([-a, a, a, -a, -a], [-a, -a, a, a, -a],
            "k-", linewidth=1.5)

    # Circles
    if circles.shape[0] > 0:
        patches = [plt.Circle((c[0], c[1]), c[2]) for c in circles]
        ax.add_collection(PatchCollection(
            patches, facecolor="#d9534f", alpha=0.5,
            edgecolor="#a94442", linewidth=0.6))

    # Rectangles
    for r in rectangles:
        cx, cy, hw, hh, angle = r
        rect = plt.Rectangle((-hw, -hh), 2*hw, 2*hh,
                              facecolor="#e67e22", alpha=0.5,
                              edgecolor="#d35400", linewidth=0.6)
        t = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
        rect.set_transform(t)
        ax.add_patch(rect)

    # Capsules
    for cap in capsules:
        cx, cy, hl, cr, angle = cap
        n = 16
        th_L = np.linspace(np.pi/2, 3*np.pi/2, n)
        th_R = np.linspace(-np.pi/2, np.pi/2, n)
        pts = np.vstack([
            np.column_stack([-hl + cr*np.cos(th_L), cr*np.sin(th_L)]),
            np.column_stack([ hl + cr*np.cos(th_R), cr*np.sin(th_R)]),
        ])
        ca, sa = np.cos(angle), np.sin(angle)
        pts = pts @ np.array([[ca, sa], [-sa, ca]]) + [cx, cy]
        ax.add_patch(plt.Polygon(pts, facecolor="#9b59b6", alpha=0.5,
                                 edgecolor="#8e44ad", linewidth=0.6))

    # Triangles
    for tri in triangles:
        cx, cy, R, angle = tri
        base = np.array([np.pi/2, np.pi/2 + 2*np.pi/3,
                          np.pi/2 + 4*np.pi/3])
        verts = np.column_stack([
            cx + R*np.cos(base + angle),
            cy + R*np.sin(base + angle)])
        ax.add_patch(plt.Polygon(verts, facecolor="#1abc9c", alpha=0.5,
                                 edgecolor="#16a085", linewidth=0.6))

    # Trajectory
    traj = np.array(trajectory)
    T = len(traj)
    if T > 1:
        colors = plt.cm.viridis(np.linspace(0, 1, T))
        for i in range(T - 1):
            ax.plot(traj[i:i+2, 0], traj[i:i+2, 1],
                    color=colors[i], linewidth=1.2)
        step = max(1, T // 10)
        for i in range(0, T, step):
            dx = np.cos(traj[i, 2]) * 0.4
            dy = np.sin(traj[i, 2]) * 0.4
            ax.annotate("", xy=(traj[i, 0]+dx, traj[i, 1]+dy),
                        xytext=(traj[i, 0], traj[i, 1]),
                        arrowprops=dict(arrowstyle="->",
                                        color=colors[i], lw=1.5))

    # Start / Goal / Final robot
    ax.plot(traj[0, 0], traj[0, 1], "o", color="#0275d8",
            markersize=8, zorder=5, label="start")
    ax.plot(goal[0], goal[1], "*", color="#5cb85c",
            markersize=14, zorder=5, label="goal")
    ax.add_patch(plt.Circle((traj[-1, 0], traj[-1, 1]), robot_radius,
                             fc="#0275d8", alpha=0.3, ec="#0275d8",
                             ls="--", lw=1.0))

    ax.set_xlim(-a - 1, a + 1)
    ax.set_ylim(-a - 1, a + 1)
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.3)


# ══════════════════════════════════════════════════════════════════════
#  Depth-scan video helper
# ══════════════════════════════════════════════════════════════════════

def depth_map_to_image(depth_2d, width=384, height=192):
    """Render an inverse-depth map (12×16) as a coloured image.

    Inverse depth ≈ [-0.6, 9.4].  Higher values = closer objects.
    """
    norm = np.clip((depth_2d + 0.6) / 10.0, 0, 1)
    gray = (norm * 255).astype(np.uint8)
    if gray.shape != (height, width):
        gray = cv2.resize(gray, (width, height),
                          interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


# ══════════════════════════════════════════════════════════════════════
#  Main evaluation
# ══════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    print("=" * 60)
    print("  Diff-Phys VLN  ──  Simple-Env Closed-Loop Evaluation")
    print("=" * 60)

    # ── Load policy ──
    policy = PolicyNetwork(
        dim_obs=4, hidden_dim=192,
        max_v=args.max_v, max_w=args.max_w,
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    print(f"[Policy] Loaded {args.checkpoint}  "
          f"(iter {ckpt.get('iter', '?')})")

    # ── Create environment (batch_size=1 for evaluation) ──
    env = SimpleNavEnv(
        batch_size=1, device=device,
        arena_size=args.arena_size,
        robot_radius=args.robot_radius,
        max_speed=args.max_v,
        camera_height=args.camera_height,
        **({"h_fov": args.h_fov} if args.h_fov is not None else {}),
        **({"v_fov": args.v_fov} if args.v_fov is not None else {}),
        obstacle_height=args.obstacle_height,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    for ep in range(args.num_episodes):
        env.reset()
        state = env.state.clone()  # (1, 3)
        goal = env.goal.clone()    # (1, 2)
        hx = None

        traj = [state[0].cpu().numpy().copy()]
        v_hist, w_hist, dist_hist, depth_frames = [], [], [], []

        reached = collision = False

        for step in range(args.max_steps):
            with torch.no_grad():
                depth_map = env.render_depth(state)        # (1, 1, 12, 16)
                obs = env.build_obs(state)                 # (1, 4)
                v_k, w_k, hx = policy(depth_map, obs, hx)  # (1,1), (1,1)

            # Record
            v_hist.append(float(v_k))
            w_hist.append(float(w_k))
            depth_frames.append(
                depth_map.squeeze().cpu().numpy().copy())  # (12, 16)

            # Kinematics integration (no grad needed for eval)
            theta = state[:, 2:3]
            x_new = state[:, 0:1] + v_k * torch.cos(theta) * args.dt
            y_new = state[:, 1:2] + v_k * torch.sin(theta) * args.dt
            theta_new = theta + w_k * args.dt
            state = torch.cat([x_new, y_new, theta_new], dim=-1)

            traj.append(state[0].cpu().numpy().copy())

            # Obstacle distance
            od = float(env.compute_obstacle_distances(state))
            dist_hist.append(od)

            if od < 0:
                collision = True
                print(f"  ep {ep}: step {step} COLLISION  d={od:.3f}")
                break

            d2g = float(torch.hypot(state[0, 0] - goal[0, 0],
                                     state[0, 1] - goal[0, 1]))
            if d2g < args.goal_tolerance:
                reached = True
                print(f"  ep {ep}: step {step} GOAL  d={d2g:.2f}m")
                break

        final_dist = float(torch.hypot(state[0, 0] - goal[0, 0],
                                        state[0, 1] - goal[0, 1]))
        results.append({
            "reached": reached, "collision": collision,
            "steps": len(traj) - 1, "final_dist": final_dist,
        })

        # ── Save per-episode outputs ──
        prefix = os.path.join(args.output_dir, f"ep_{ep:03d}")
        traj_np = np.array(traj)
        goal_np = goal[0].cpu().numpy()

        # Extract obstacle data for plotting
        circ = env.circles[0].cpu().numpy()
        rect = env.rectangles[0].cpu().numpy()
        caps = env.capsules[0].cpu().numpy()
        tris = env.triangles[0].cpu().numpy()

        # 4-panel figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        status = "GOAL" if reached else ("COLLISION" if collision else "TIMEOUT")
        fig.suptitle(f"Episode {ep}  —  {status}  "
                     f"(d={final_dist:.2f}m, {len(traj)-1} steps)",
                     fontsize=13, fontweight="bold")

        draw_bev(axes[0, 0], circ, rect, caps, tris,
                 args.arena_size, args.robot_radius, traj, goal_np,
                 title="BEV: Arena / Obstacles / Trajectory")

        t_ax = np.arange(len(v_hist)) * args.dt
        axes[0, 1].set_title("Linear Velocity v(t)")
        axes[0, 1].plot(t_ax, v_hist, color="#0275d8")
        axes[0, 1].axhline(0, color="grey", ls="--", lw=0.5)
        axes[0, 1].set_xlabel("time (s)")
        axes[0, 1].set_ylabel("v (m/s)")
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_title("Angular Velocity ω(t)")
        axes[1, 0].plot(t_ax, w_hist, color="#f0ad4e")
        axes[1, 0].axhline(0, color="grey", ls="--", lw=0.5)
        axes[1, 0].set_xlabel("time (s)")
        axes[1, 0].set_ylabel("ω (rad/s)")
        axes[1, 0].grid(True, alpha=0.3)

        t_d = np.arange(len(dist_hist)) * args.dt
        axes[1, 1].set_title("Obstacle Clearance d(t)")
        axes[1, 1].plot(t_d, dist_hist, color="#5cb85c", label="clearance")
        axes[1, 1].axhline(0, color="#d9534f", ls="--", lw=1.2,
                            label="collision")
        d_arr = np.array(dist_hist)
        axes[1, 1].fill_between(t_d, d_arr, 0, where=(d_arr < 0),
                                 color="#d9534f", alpha=0.3)
        axes[1, 1].set_xlabel("time (s)")
        axes[1, 1].set_ylabel("d (m)")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(f"{prefix}_plot.png", dpi=120)
        plt.close(fig)

        # Depth video (2-D depth map)
        img0 = depth_map_to_image(depth_frames[0])
        h, w = img0.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        vw = cv2.VideoWriter(f"{prefix}_depth.avi", fourcc,
                             int(1 / args.dt), (w, h))
        for d in depth_frames:
            vw.write(depth_map_to_image(d))
        vw.release()

        np.save(f"{prefix}_traj.npy", traj_np)
        print(f"  ep {ep}: {status}  d={final_dist:.2f}m  "
              f"steps={len(traj)-1}  saved={prefix}_*")

    # ── Summary ──
    n = len(results)
    succ = sum(r["reached"] for r in results)
    coll = sum(r["collision"] for r in results)
    to = sum(not r["reached"] and not r["collision"] for r in results)
    avg_d = np.mean([r["final_dist"] for r in results])
    avg_s = np.mean([r["steps"] for r in results])

    print(f"\n{'=' * 60}")
    print(f"  Episodes:   {n}")
    print(f"  Success:    {succ}/{n}  ({100*succ/n:.1f}%)")
    print(f"  Collision:  {coll}/{n}  ({100*coll/n:.1f}%)")
    print(f"  Timeout:    {to}/{n}  ({100*to/n:.1f}%)")
    print(f"  Avg dist:   {avg_d:.2f}m")
    print(f"  Avg steps:  {avg_s:.1f}")
    print(f"{'=' * 60}")

    import json
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump({"n": n, "success": succ/n, "collision": coll/n,
                   "timeout": to/n, "avg_dist": avg_d,
                   "avg_steps": avg_s, "episodes": results}, f, indent=2)
    print(f"Results → {args.output_dir}/")


if __name__ == "__main__":
    main()
