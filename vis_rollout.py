#!/usr/bin/env python3
"""
Visualise rollout: BEV trajectory with velocity arrows + depth snapshots.

Usage:
    python vis_rollout.py --checkpoint checkpoints-3d/policy_001000.pth
    python vis_rollout.py --checkpoint checkpoints-3d/policy_001000.pth --n-scenes 5
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon
from matplotlib.transforms import Affine2D
from matplotlib.collections import LineCollection
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diff_phys_vln.sim_env import SimpleNavEnv
from diff_phys_vln.model import PolicyNetwork
from diff_phys_vln.kinematics import DifferentiableDiffDrive


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n-scenes", type=int, default=10)
    p.add_argument("--rollout-steps", type=int, default=150)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--n-snapshots", type=int, default=6,
                   help="Number of depth snapshots per scene")
    p.add_argument("--output-dir", default="vis_rollout")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def draw_obstacles_on_ax(ax, env, idx):
    """Draw all obstacles for batch sample `idx` on the given axes."""
    circ = env.circles[idx].numpy()
    for j in range(env.n_circles):
        cx, cy, r = circ[j]
        if r > 0:
            ax.add_patch(Circle((cx, cy), r, fc="#4a90d9", ec="k", lw=0.4, alpha=0.6))

    rect = env.rectangles[idx].numpy()
    for j in range(env.n_rectangles):
        cx, cy, hw, hh, angle = rect[j]
        if hw > 0:
            p = MplPolygon([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)],
                           closed=True, fc="#e8a838", ec="k", lw=0.4, alpha=0.6)
            t = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
            p.set_transform(t)
            ax.add_patch(p)

    cap = env.capsules[idx].numpy()
    for j in range(env.n_capsules):
        cx, cy, hl, r, angle = cap[j]
        if hl > 0:
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            dx, dy = hl * cos_a, hl * sin_a
            ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy],
                    color="#d94a4a", lw=r * 18, solid_capstyle="round", alpha=0.6)

    tri_verts = env._tri_verts[idx].numpy()
    tri = env.triangles[idx].numpy()
    for j in range(env.n_triangles):
        if tri[j, 2] > 0:
            ax.add_patch(MplPolygon(tri_verts[j], closed=True,
                                    fc="#59b359", ec="k", lw=0.4, alpha=0.6))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    N = args.n_scenes
    T = args.rollout_steps
    n_snap = args.n_snapshots
    snap_steps = np.linspace(0, T - 1, n_snap, dtype=int)

    env = SimpleNavEnv(batch_size=N, device=device)
    policy = PolicyNetwork(dim_obs=4, hidden_dim=192,
                           max_v=args.max_v, max_w=args.max_w)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    print(f"Loaded {args.checkpoint} (iter {ckpt.get('iter', '?')})")

    kin = DifferentiableDiffDrive(grad_decay=0.4)

    env.reset()
    state = env.state.clone()
    hx = None

    traj = [state.numpy().copy()]
    vel_log = []          # (v, w) per step
    depth_snaps = {}      # step_idx -> (N, 12, 16) numpy

    print(f"Running rollout for {N} scenes, {T} steps …")
    for t in range(T):
        with torch.no_grad():
            depth = env.render_depth(state)
            depth_noisy = depth + torch.randn_like(depth) * 0.02
            obs = env.build_obs(state)
            v_k, w_k, hx = policy(depth_noisy, obs, hx)

        if t in snap_steps:
            depth_snaps[t] = depth[: , 0].numpy().copy()  # (N, 12, 16)

        vel_log.append((v_k.squeeze(-1).numpy().copy(),
                        w_k.squeeze(-1).numpy().copy()))

        with torch.no_grad():
            state = kin(state, v_k, w_k, args.dt)
        traj.append(state.numpy().copy())

    traj = np.array(traj)      # (T+1, N, 3)
    vs = np.array([vl[0] for vl in vel_log])   # (T, N)
    ws = np.array([vl[1] for vl in vel_log])   # (T, N)

    print("Drawing figures …")
    for i in range(N):
        n_cols = n_snap
        fig = plt.figure(figsize=(3.5 * n_cols, 9))
        gs = gridspec.GridSpec(2, n_cols, height_ratios=[1.6, 1],
                               hspace=0.25, wspace=0.3)

        # ── Top: BEV spanning all columns ──
        ax_bev = fig.add_subplot(gs[0, :])
        ax_bev.set_aspect("equal")
        S = env.arena_size
        ax_bev.set_xlim(-S, S)
        ax_bev.set_ylim(-S, S)
        ax_bev.set_facecolor("#f5f5f5")

        draw_obstacles_on_ax(ax_bev, env, i)

        # Trajectory as coloured line
        pts = traj[:, i, :2]
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        t_norm = np.linspace(0, 1, len(segments))
        lc = LineCollection(segments, cmap="viridis", linewidth=1.5)
        lc.set_array(t_norm)
        ax_bev.add_collection(lc)

        # Velocity arrows at snapshot steps
        for si, t_idx in enumerate(snap_steps):
            x, y, theta = traj[t_idx, i]
            v_val = vs[t_idx, i]
            w_val = ws[t_idx, i]
            speed = v_val * args.dt * 8  # scale for visibility
            dx = speed * math.cos(theta)
            dy = speed * math.sin(theta)
            color = plt.cm.viridis(t_norm[min(t_idx, len(t_norm) - 1)])
            ax_bev.annotate(
                "", xy=(x + dx, y + dy), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color,
                                lw=2.5, mutation_scale=14))
            ax_bev.plot(x, y, "o", color=color, ms=5, zorder=5)
            ax_bev.text(x + 0.15, y + 0.25,
                        f"t={t_idx}\nv={v_val:.2f}\nw={w_val:+.2f}",
                        fontsize=6, color=color,
                        bbox=dict(fc="white", alpha=0.7, pad=1, lw=0))

        # Start & goal
        ax_bev.plot(traj[0, i, 0], traj[0, i, 1], "o", color="#d62728",
                    ms=9, zorder=10, label="start")
        gx, gy = env.goal[i].numpy()
        ax_bev.plot(gx, gy, "*", color="#2ca02c", ms=14, zorder=10, label="goal")
        ax_bev.legend(loc="upper left", fontsize=8)
        ax_bev.grid(True, alpha=0.2)
        final_d = math.hypot(traj[-1, i, 0] - gx, traj[-1, i, 1] - gy)
        ax_bev.set_title(f"Scene {i}  |  final_d={final_d:.2f}m  |  "
                         f"avg_v={vs[:,i].mean():.2f}  avg|w|={np.abs(ws[:,i]).mean():.2f}",
                         fontsize=10, fontweight="bold")

        # ── Bottom row: depth snapshots ──
        for si, t_idx in enumerate(snap_steps):
            ax_d = fig.add_subplot(gs[1, si])
            d = depth_snaps[t_idx][i]  # (12, 16)
            im = ax_d.imshow(d, cmap="magma", aspect="auto", origin="upper",
                             vmin=-0.6, vmax=5.0)
            v_val = vs[t_idx, i]
            w_val = ws[t_idx, i]
            ax_d.set_title(f"t={t_idx}  v={v_val:.2f} w={w_val:+.2f}",
                           fontsize=8)
            ax_d.set_xticks([])
            ax_d.set_yticks([])

        # Colorbar for last depth subplot
        cbar = fig.colorbar(im, ax=[fig.axes[-j] for j in range(1, n_snap + 1)],
                            fraction=0.02, pad=0.02, label="inv depth")

        path = out / f"scene_{i:02d}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  {path}")

    print(f"\nDone – {N} figures in {out}/")


if __name__ == "__main__":
    main()
