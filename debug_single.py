"""Single-case debug trainer: load ONE scene from a dataset by scene_id,
train the policy on it for N iterations, and produce comprehensive diagnostics.

Outputs (all in --out-dir):
    scene_info.txt          – scene metadata (start, goal, obstacles, heading offset)
    iter_log.jsonl          – per-iter JSON: losses, gradient norms per component,
                              status (reached / collided / timeout)
    loss_curves.png         – 3×3 grid of all loss components over training
    grad_curves.png         – per-component gradient norm curves
    status_timeline.png     – colour-coded timeline of reach/collision/timeout
    bev_iter_XXXX.png       – BEV snapshot at key iterations
    vw_iter_XXXX.png        – v/w/cos_err time-series at key iterations
    depth_iter_XXXX.png     – depth strip at key iterations
    summary.png             – final combined overview figure

Usage:
    python debug_single.py checkpoint.pth \\
        --dataset-dir rect-dataset-common --scene-id 42 \\
        --out-dir debug_scene42
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D

from model import PolicyNetwork
from kinematics import DifferentiableDiffDrive
from losses import DiffPhysVLNLoss
from sim_env import SimpleNavEnv
from dataset import SceneDataset


# ======================================================================
#  CLI
# ======================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Single-case debug trainer")
    p.add_argument("checkpoint", type=str, help="Policy checkpoint (.pth)")
    p.add_argument("--dataset-dir", type=str, required=True)
    p.add_argument("--scene-id", type=int, required=True)
    p.add_argument("--segment-start", type=float, default=0.0,
                   help="Start distance along the A* path (metres)")
    p.add_argument("--segment-length", type=float, default=8.0,
                   help="Segment length in metres")
    p.add_argument("--heading", type=float, default=None,
                   help="Override initial heading (radians); default: toward goal")
    p.add_argument("--out-dir", type=str, default="debug_out")
    p.add_argument("--train-iters", type=int, default=300)
    p.add_argument("--rollout-steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--grad-decay", type=float, default=0.4)
    p.add_argument("--stop-radius", type=float, default=0.5)
    p.add_argument("--collision-safe-margin", type=float, default=0.35)
    p.add_argument("--arena-size", type=float, default=17)
    p.add_argument("--vis-interval", type=int, default=25,
                   help="Save BEV/depth/vw snapshots every N iters")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--robot-width", type=float, default=0.5)
    p.add_argument("--robot-length", type=float, default=0.7)
    return p.parse_args()


# ======================================================================
#  Drawing helpers
# ======================================================================

def draw_obstacles_on_ax(ax, env, idx=0):
    """Draw all obstacle shapes for batch sample `idx`."""
    c_np = env.circles[idx].cpu().numpy()
    for cx, cy, r in c_np:
        if r > 0:
            ax.add_patch(plt.Circle((cx, cy), r,
                         fc="#d9534f", alpha=0.35, ec="#a94442", lw=0.6))
    r_np = env.rectangles[idx].cpu().numpy()
    for cx, cy, hw, hh, angle in r_np:
        if hw > 0 and hh > 0:
            rect = plt.Rectangle((-hw, -hh), 2*hw, 2*hh,
                                 fc="#e67e22", alpha=0.35, ec="#d35400", lw=0.6)
            t2 = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
            rect.set_transform(t2)
            ax.add_patch(rect)
    cap_np = env.capsules[idx].cpu().numpy()
    for cx, cy, hl, cr, angle in cap_np:
        if hl > 0 and cr > 0:
            al = np.linspace(np.pi/2, 3*np.pi/2, 16)
            ar = np.linspace(-np.pi/2, np.pi/2, 16)
            pts = np.vstack([
                np.column_stack([-hl + cr*np.cos(al), cr*np.sin(al)]),
                np.column_stack([ hl + cr*np.cos(ar), cr*np.sin(ar)]),
            ])
            ca, sa = np.cos(angle), np.sin(angle)
            pts = pts @ np.array([[ca, sa], [-sa, ca]]) + [cx, cy]
            ax.add_patch(plt.Polygon(pts, fc="#9b59b6", alpha=0.35,
                                     ec="#8e44ad", lw=0.6))
    tri_np = env.triangles[idx].cpu().numpy()
    for cx, cy, R, angle in tri_np:
        if R > 0:
            ba = np.array([np.pi/2, np.pi/2 + 2*np.pi/3, np.pi/2 + 4*np.pi/3])
            verts = np.column_stack([cx + R*np.cos(ba+angle),
                                     cy + R*np.sin(ba+angle)])
            ax.add_patch(plt.Polygon(verts, fc="#1abc9c", alpha=0.35,
                                     ec="#16a085", lw=0.6))


# ======================================================================
#  Rollout (no grad) — collect trajectory, depths, records
# ======================================================================

@torch.no_grad()
def rollout_no_grad(env, policy, kinematics, dt, T):
    state = env.state.clone()
    h = None
    records, depths = [], []
    for t in range(T):
        depth = env.render_depth(state)
        obs = env.build_obs(state)
        v_k, w_k, h = policy(depth + torch.randn_like(depth) * 0.02, obs, h)
        state = kinematics(state, v_k, w_k, dt)
        od = env.compute_obstacle_distances(state)
        gd = (env.goal - state[:, :2]).norm(p=2, dim=-1)
        cur_h = state[0, 2].item()
        dx_g = env.goal[0, 0] - state[0, 0]
        dy_g = env.goal[0, 1] - state[0, 1]
        dg = (dx_g**2 + dy_g**2 + 1e-4).sqrt()
        ce = (math.cos(cur_h)*dx_g + math.sin(cur_h)*dy_g) / dg
        records.append(dict(
            t=t, v=v_k[0, 0].item(), w=w_k[0, 0].item(),
            goal_d=gd[0].item(), obs_d=od[0].item(),
            heading_deg=math.degrees(cur_h), cos_err=ce.item(),
            x=state[0, 0].item(), y=state[0, 1].item(),
        ))
        depths.append(depth[0, 0].cpu().numpy())
    return records, depths


# ======================================================================
#  One training iteration (with grad)
# ======================================================================

def train_one_iter(env, policy, kinematics, criterion, dt, T,
                   coef_w_mag=0.1, coef_heading=0.3):
    state = env.state.clone()
    h = None
    v_history, target_v_history = [], []
    obs_dist_history, goal_dist_history = [], []
    heading_align_history, v_seq, w_seq = [], [], []
    state_history = [state]

    for t in range(T):
        depth = env.render_depth(state)
        depth = depth + torch.randn_like(depth) * 0.02
        obs = env.build_obs(state)
        v_k, w_k, h = policy(depth, obs, h)
        ctl_dt = random.normalvariate(dt, dt * 0.1)
        state = kinematics(state, v_k, w_k, ctl_dt)

        theta = state[:, 2:3]
        vel_global = torch.cat([v_k * torch.cos(theta),
                                v_k * torch.sin(theta)], dim=-1)
        target_vel = env.target_velocity(state)
        obs_d = env.compute_obstacle_distances(state)
        goal_d = (env.goal - state[:, :2]).norm(p=2, dim=-1)
        heading_align = obs[:, 0] / obs[:, 2].clamp(min=1e-3)

        v_history.append(vel_global)
        target_v_history.append(target_vel)
        obs_dist_history.append(obs_d)
        goal_dist_history.append(goal_d)
        heading_align_history.append(heading_align)
        v_seq.append(v_k)
        w_seq.append(w_k)
        state_history.append(state)

    v_hist = torch.stack(v_history, 0)
    tv_hist = torch.stack(target_v_history, 0)
    od_hist = torch.stack(obs_dist_history, 0)
    gd_hist = torch.stack(goal_dist_history, 0)
    ha_hist = torch.stack(heading_align_history, 0)
    vs = torch.stack(v_seq, 0)
    ws = torch.stack(w_seq, 0)

    losses = criterion(v_hist, tv_hist, od_hist, vs, ws, gd_hist, ha_hist)

    sh = torch.stack(state_history[1:], 0)
    theta = sh[:, :, 2]
    dx_g = env.goal[None, :, 0] - sh[:, :, 0]
    dy_g = env.goal[None, :, 1] - sh[:, :, 1]
    dist_g = (dx_g.pow(2) + dy_g.pow(2) + 1e-4).sqrt()
    cos_err = (torch.cos(theta) * dx_g + torch.sin(theta) * dy_g) / dist_g
    l_heading = (1.0 - cos_err).mean()
    w_gate = cos_err.detach().clamp(min=0.0)
    l_w_mag = (w_gate * ws[:, :, 0].pow(2)).mean()

    total = (losses["total"]
             + coef_w_mag * l_w_mag
             + coef_heading * l_heading)

    all_losses = {**losses, "heading": l_heading, "w_mag": l_w_mag,
                  "full_total": total}
    return total, all_losses, vs, ws, od_hist, gd_hist


# ======================================================================
#  Per-component gradient norm
# ======================================================================

def compute_per_component_grad_norms(total_loss, all_losses, policy,
                                     coef_w_mag, coef_heading):
    """Backward the total loss, then estimate each component's contribution
    to the overall gradient norm via separate backward passes."""
    grad_norms = {}
    component_coefs = {
        "goal": 1.0, "collision": 2.0, "speed": 0.5,
        "goal_pos": 0.5, "stop": 1.0, "smooth": 1.0,
        "heading": coef_heading, "w_mag": coef_w_mag,
    }
    for name, coef in component_coefs.items():
        if name in all_losses:
            policy.zero_grad()
            lv = coef * all_losses[name]
            try:
                lv.backward(retain_graph=True)
                gn = sum(p.grad.norm().item()
                         for p in policy.parameters() if p.grad is not None)
            except RuntimeError:
                gn = 0.0
            grad_norms[name] = gn
    return grad_norms


# ======================================================================
#  Snapshot: BEV + depth + v/w curves
# ======================================================================

def save_snapshot(out_dir, tag, env, policy, kinematics, dt, T, start_xy,
                  heading0, goal_xy):
    policy.eval()
    records, depths = rollout_no_grad(env, policy, kinematics, dt, T)
    policy.train()

    sx, sy = start_xy
    sh = heading0
    gx, gy = goal_xy

    # -- BEV --
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    a = env.arena_size
    ax.set_xlim(-a - 1, a + 1)
    ax.set_ylim(-a - 1, a + 1)
    ax.add_patch(plt.Rectangle((-a, -a), 2*a, 2*a, fill=False, ec="k", lw=2))
    draw_obstacles_on_ax(ax, env)
    xs = [sx] + [r['x'] for r in records]
    ys = [sy] + [r['y'] for r in records]
    colors = plt.cm.viridis(np.linspace(0, 1, len(xs) - 1))
    for i in range(len(xs) - 1):
        ax.plot(xs[i:i+2], ys[i:i+2], color=colors[i], lw=1.5, zorder=5)
    ax.plot(sx, sy, "o", color="#0275d8", ms=10, zorder=10, label="start")
    arr = 0.8
    ax.annotate("", xy=(sx + arr*math.cos(sh), sy + arr*math.sin(sh)),
                xytext=(sx, sy),
                arrowprops=dict(arrowstyle="-|>", color="blue", lw=2))
    ax.plot(gx, gy, "*", color="#2ca02c", ms=16, zorder=10, label="goal")
    fd = records[-1]['goal_d']
    collided = any(r['obs_d'] <= 0 for r in records)
    reached = fd < 0.5
    status = "REACHED" if reached else ("COLLIDED" if collided else "TIMEOUT")
    ax.set_title(f"{tag}  |  final_d={fd:.2f}m  |  {status}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"bev_{tag}.png"), dpi=120,
                bbox_inches="tight")
    plt.close(fig)

    # -- v / w / cos_err --
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ts = [r['t'] for r in records]
    axes[0].plot(ts, [r['v'] for r in records], "b-", lw=1)
    axes[0].set_ylabel("v (m/s)")
    axes[0].set_title(f"Linear velocity  [{tag}]")
    axes[1].plot(ts, [r['w'] for r in records], color="orange", lw=1)
    axes[1].axhline(0, color="gray", ls="--", lw=0.5)
    axes[1].set_ylabel("ω (rad/s)")
    axes[1].set_title("Angular velocity")
    axes[2].plot(ts, [r['cos_err'] for r in records], "g-", lw=1)
    axes[2].axhline(0, color="gray", ls="--", lw=0.5)
    axes[2].set_ylabel("cos(heading_err)")
    axes[2].set_title("Heading alignment (1=aligned, -1=opposite)")
    axes[3].plot(ts, [r['obs_d'] for r in records], "r-", lw=1, label="clearance")
    axes[3].plot(ts, [r['goal_d'] for r in records], "m--", lw=1, label="goal dist")
    axes[3].axhline(0, color="gray", ls="--", lw=0.5)
    axes[3].legend(fontsize=9)
    axes[3].set_xlabel("step")
    axes[3].set_ylabel("distance (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"vw_{tag}.png"), dpi=120,
                bbox_inches="tight")
    plt.close(fig)

    # -- Depth strip --
    snaps = [0, 1, 5, 10, 20, 50, 100, 149]
    snaps = [i for i in snaps if i < T]
    n = len(snaps)
    fig, axes = plt.subplots(1, n, figsize=(2.5*n, 2.5))
    if n == 1:
        axes = [axes]
    for col, idx in enumerate(snaps):
        d = depths[idx]
        vmax = max(float(np.percentile(d, 99)), 0.1)
        axes[col].imshow(d, cmap="magma", aspect="auto", origin="upper",
                         vmin=0, vmax=vmax)
        r = records[idx]
        axes[col].set_title(f"t={idx}\nv={r['v']:.2f} w={r['w']:+.2f}",
                            fontsize=7)
        axes[col].set_xticks([])
        axes[col].set_yticks([])
    fig.suptitle(f"Depth  [{tag}]", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"depth_{tag}.png"), dpi=120,
                bbox_inches="tight")
    plt.close(fig)

    return records


# ======================================================================
#  Main
# ======================================================================

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    print(f"Device: {device}")
    print(f"Output: {out_dir}")

    # ── Load scene from dataset ──
    ds = SceneDataset(args.dataset_dir, segment_length=args.segment_length,
                      device=device)
    scene = ds._get_scene(args.scene_id)

    from path_planning import compute_path_length, interpolate_along_path
    n_wp = scene["path_n_waypoints"]
    path_arr = scene["path"][:n_wp]
    path_len = scene["path_length"]

    seg_start = args.segment_start
    seg_end = min(seg_start + args.segment_length, path_len)
    start_pt = interpolate_along_path(path_arr, seg_start)
    goal_pt = interpolate_along_path(path_arr, seg_end)

    if args.heading is not None:
        heading0 = args.heading
    else:
        dx = goal_pt[0] - start_pt[0]
        dy = goal_pt[1] - start_pt[1]
        heading0 = math.atan2(dy, dx)

    print(f"Scene {args.scene_id}: path_len={path_len:.2f}m, "
          f"segment=[{seg_start:.1f}, {seg_end:.1f}]m")
    print(f"Start: ({start_pt[0]:.2f}, {start_pt[1]:.2f}), "
          f"heading={math.degrees(heading0):.1f}°")
    print(f"Goal:  ({goal_pt[0]:.2f}, {goal_pt[1]:.2f})")

    # ── Build env (batch_size=1) and inject scene data ──
    n_circ = scene["circles"].shape[0]
    n_rect = scene["rectangles"].shape[0]
    n_caps = scene["capsules"].shape[0]
    n_tri = scene["triangles"].shape[0]

    env = SimpleNavEnv(
        batch_size=1, device=device, arena_size=args.arena_size,
        n_circles=n_circ, n_rectangles=n_rect,
        n_capsules=n_caps, n_triangles=n_tri,
        robot_width=args.robot_width, robot_length=args.robot_length,
        max_speed=args.max_v,
    )
    env.circles = torch.from_numpy(scene["circles"]).unsqueeze(0).to(device)
    env.rectangles = torch.from_numpy(scene["rectangles"]).unsqueeze(0).to(device)
    env.capsules = torch.from_numpy(scene["capsules"]).unsqueeze(0).to(device)
    env.triangles = torch.from_numpy(scene["triangles"]).unsqueeze(0).to(device)
    env._precompute_derived()
    env.state = torch.tensor([[start_pt[0], start_pt[1], heading0]],
                             dtype=torch.float32, device=device)
    env.goal = torch.tensor([[goal_pt[0], goal_pt[1]]],
                            dtype=torch.float32, device=device)
    env.margin = torch.tensor([scene["margin"]], dtype=torch.float32,
                              device=device)

    d0 = env.compute_obstacle_distances(env.state)
    angle_to_goal = math.atan2(goal_pt[1] - start_pt[1],
                               goal_pt[0] - start_pt[0])
    offset = ((angle_to_goal - heading0) + math.pi) % (2*math.pi) - math.pi
    dist = math.hypot(goal_pt[0] - start_pt[0], goal_pt[1] - start_pt[1])
    print(f"Heading offset: {math.degrees(offset):.1f}°, "
          f"straight-line dist: {dist:.2f}m")
    print(f"Initial clearance: {d0[0].item():.3f}m")

    # ── Save scene info ──
    info = {
        "scene_id": args.scene_id,
        "dataset_dir": args.dataset_dir,
        "segment": [seg_start, seg_end],
        "start": [float(start_pt[0]), float(start_pt[1])],
        "goal": [float(goal_pt[0]), float(goal_pt[1])],
        "heading_rad": heading0,
        "heading_deg": math.degrees(heading0),
        "heading_offset_deg": math.degrees(offset),
        "straight_line_dist": dist,
        "path_length": path_len,
        "initial_clearance": d0[0].item(),
        "margin": float(scene["margin"]),
        "checkpoint": args.checkpoint,
    }
    with open(out_dir / "scene_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"Saved → {out_dir / 'scene_info.json'}")

    # ── Load policy ──
    policy = PolicyNetwork(dim_obs=4, hidden_dim=192,
                           max_v=args.max_v, max_w=args.max_w).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt["policy"])
    policy.train()
    print(f"Loaded: {args.checkpoint}")

    kinematics = DifferentiableDiffDrive(grad_decay=args.grad_decay).to(device)
    criterion = DiffPhysVLNLoss(
        coef_goal=1.0, coef_collision=2.0, coef_speed=0.5,
        coef_goal_pos=0.5, coef_stop=1.0,
        coef_smooth_v=0.01, coef_smooth_w=0.01,
        window=30, collision_safe_margin=args.collision_safe_margin,
        max_speed=args.max_v, stop_radius=args.stop_radius,
    ).to(device)
    optim = AdamW(policy.parameters(), lr=args.lr)

    coef_w_mag = 0.1
    coef_heading = 0.3

    # ── Pre-training snapshot ──
    print("\n=== Pre-training snapshot ===")
    start_xy = (start_pt[0], start_pt[1])
    goal_xy = (goal_pt[0], goal_pt[1])
    recs_pre = save_snapshot(out_dir, "iter_0000", env, policy, kinematics,
                             args.dt, args.rollout_steps, start_xy,
                             heading0, goal_xy)
    print(f"  final_d={recs_pre[-1]['goal_d']:.2f}m")

    # ── Training loop ──
    LOSS_KEYS = ["full_total", "total", "goal", "collision", "smooth",
                 "speed", "goal_pos", "stop", "heading", "w_mag"]
    GRAD_KEYS = ["goal", "collision", "speed", "goal_pos", "stop",
                 "smooth", "heading", "w_mag"]
    loss_log = {k: [] for k in LOSS_KEYS}
    grad_log = {k: [] for k in GRAD_KEYS}
    total_grad_norms = []
    status_log = []  # list of dicts: {reached, collided, timeout, final_d, min_od}

    log_f = open(out_dir / "iter_log.jsonl", "w")

    print(f"\n=== Training {args.train_iters} iters on scene {args.scene_id} ===")
    for it in range(args.train_iters):
        total, all_losses, vs, ws, od_hist, gd_hist = train_one_iter(
            env, policy, kinematics, criterion, args.dt, args.rollout_steps,
            coef_w_mag, coef_heading)

        # Per-component gradient norms (before optimizer step clears the graph)
        per_grad = compute_per_component_grad_norms(
            total, all_losses, policy, coef_w_mag, coef_heading)

        optim.zero_grad()
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
        optim.step()

        # Record losses
        for k in LOSS_KEYS:
            loss_log[k].append(float(all_losses[k]))
        for k in GRAD_KEYS:
            grad_log[k].append(per_grad.get(k, 0.0))
        total_grad_norms.append(float(gn))

        # Status
        with torch.no_grad():
            final_d = float(gd_hist[-1, 0])
            min_od = float(od_hist[:, 0].min())
            reached = final_d < args.stop_radius
            collided = min_od <= 0
            timeout = (not reached) and (not collided)
        status_log.append(dict(reached=reached, collided=collided,
                               timeout=timeout, final_d=final_d,
                               min_obs_d=min_od))

        # JSONL log
        rec = {
            "iter": it,
            "losses": {k: float(all_losses[k]) for k in LOSS_KEYS},
            "grad_norms": per_grad,
            "total_grad_norm": float(gn),
            "status": status_log[-1],
        }
        log_f.write(json.dumps(rec) + "\n")

        if (it + 1) % 10 == 0 or it == 0:
            st = "REACH" if reached else ("COLL" if collided else "TIME")
            print(f"  iter {it+1:4d}: loss={float(total):.4f} "
                  f"coll={float(all_losses['collision']):.3f} "
                  f"hdg={float(all_losses['heading']):.3f} "
                  f"gpos={float(all_losses['goal_pos']):.3f} "
                  f"fd={final_d:.2f} od={min_od:.3f} "
                  f"gn={float(gn):.3f} [{st}]")

        if (it + 1) % args.vis_interval == 0:
            tag = f"iter_{it+1:04d}"
            save_snapshot(out_dir, tag, env, policy, kinematics,
                          args.dt, args.rollout_steps, start_xy,
                          heading0, goal_xy)

    log_f.close()

    # ── Post-training snapshot ──
    print("\n=== Post-training snapshot ===")
    recs_post = save_snapshot(out_dir, f"iter_{args.train_iters:04d}_final",
                              env, policy, kinematics, args.dt,
                              args.rollout_steps, start_xy, heading0, goal_xy)
    print(f"  final_d={recs_post[-1]['goal_d']:.2f}m")

    # ==================================================================
    #  Visualization: Loss curves (3×3 grid)
    # ==================================================================
    iters = np.arange(1, args.train_iters + 1)
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    plot_items = [
        ("full_total", "Total loss"), ("collision", "Collision"),
        ("heading", "Heading"), ("goal_pos", "Goal position"),
        ("speed", "Speed"), ("w_mag", "ω magnitude"),
        ("goal", "Goal guidance"), ("smooth", "Smoothness"),
    ]
    for idx, (key, title) in enumerate(plot_items):
        r, c = idx // 3, idx % 3
        axes[r, c].plot(iters, loss_log[key], lw=0.8)
        axes[r, c].set_title(title)
        axes[r, c].set_xlabel("iter")
        axes[r, c].grid(True, alpha=0.3)
    axes[2, 2].plot(iters, total_grad_norms, lw=0.8, color="purple")
    axes[2, 2].set_title("Total gradient norm")
    axes[2, 2].set_xlabel("iter")
    axes[2, 2].grid(True, alpha=0.3)
    fig.suptitle(f"Loss curves — scene {args.scene_id}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_dir / 'loss_curves.png'}")

    # ==================================================================
    #  Visualization: Per-component gradient norm curves
    # ==================================================================
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for idx, key in enumerate(GRAD_KEYS):
        r, c = idx // 4, idx % 4
        axes[r, c].plot(iters, grad_log[key], lw=0.8)
        axes[r, c].set_title(f"∇ {key}")
        axes[r, c].set_xlabel("iter")
        axes[r, c].grid(True, alpha=0.3)
    fig.suptitle(f"Per-component gradient norms — scene {args.scene_id}",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "grad_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_dir / 'grad_curves.png'}")

    # ==================================================================
    #  Visualization: Status timeline
    # ==================================================================
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)

    # 1. Colour-coded status bar
    status_colors = []
    for s in status_log:
        if s["reached"]:
            status_colors.append("#2ecc71")      # green
        elif s["collided"]:
            status_colors.append("#e74c3c")      # red
        else:
            status_colors.append("#f39c12")      # orange (timeout)
    axes[0].bar(iters, 1, color=status_colors, width=1.0)
    axes[0].set_yticks([])
    axes[0].set_title("Status: green=REACHED  red=COLLIDED  orange=TIMEOUT")

    # 2. Final distance over training
    final_ds = [s["final_d"] for s in status_log]
    axes[1].plot(iters, final_ds, lw=0.8, color="#3498db")
    axes[1].axhline(args.stop_radius, color="green", ls="--", lw=0.8,
                    label=f"stop_radius={args.stop_radius}")
    axes[1].set_ylabel("final dist (m)")
    axes[1].set_title("Final distance to goal")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # 3. Min obstacle distance over training
    min_ods = [s["min_obs_d"] for s in status_log]
    axes[2].plot(iters, min_ods, lw=0.8, color="#e74c3c")
    axes[2].axhline(0, color="black", ls="--", lw=0.8)
    axes[2].set_ylabel("min obs dist (m)")
    axes[2].set_xlabel("iter")
    axes[2].set_title("Minimum obstacle clearance (negative = collision)")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"Training status — scene {args.scene_id}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "status_timeline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_dir / 'status_timeline.png'}")

    # ==================================================================
    #  Summary figure: BEV before/after + key metrics
    # ==================================================================
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.3)

    # Before BEV
    ax_bev0 = fig.add_subplot(gs[0, 0])
    ax_bev0.set_aspect("equal")
    a = env.arena_size
    ax_bev0.set_xlim(-a - 1, a + 1)
    ax_bev0.set_ylim(-a - 1, a + 1)
    draw_obstacles_on_ax(ax_bev0, env)
    xs0 = [start_xy[0]] + [r['x'] for r in recs_pre]
    ys0 = [start_xy[1]] + [r['y'] for r in recs_pre]
    ax_bev0.plot(xs0, ys0, "b-", lw=1.5, alpha=0.7)
    ax_bev0.plot(*start_xy, "bo", ms=8, zorder=10)
    ax_bev0.plot(*goal_xy, "*", color="#2ca02c", ms=14, zorder=10)
    ax_bev0.set_title(f"Before (fd={recs_pre[-1]['goal_d']:.2f}m)", fontsize=10)
    ax_bev0.grid(True, alpha=0.2)

    # After BEV
    ax_bev1 = fig.add_subplot(gs[0, 1])
    ax_bev1.set_aspect("equal")
    ax_bev1.set_xlim(-a - 1, a + 1)
    ax_bev1.set_ylim(-a - 1, a + 1)
    draw_obstacles_on_ax(ax_bev1, env)
    xs1 = [start_xy[0]] + [r['x'] for r in recs_post]
    ys1 = [start_xy[1]] + [r['y'] for r in recs_post]
    ax_bev1.plot(xs1, ys1, "b-", lw=1.5, alpha=0.7)
    ax_bev1.plot(*start_xy, "bo", ms=8, zorder=10)
    ax_bev1.plot(*goal_xy, "*", color="#2ca02c", ms=14, zorder=10)
    ax_bev1.set_title(f"After {args.train_iters} iters "
                      f"(fd={recs_post[-1]['goal_d']:.2f}m)", fontsize=10)
    ax_bev1.grid(True, alpha=0.2)

    # Loss curve (total)
    ax_loss = fig.add_subplot(gs[0, 2:])
    ax_loss.plot(iters, loss_log["full_total"], lw=0.8, label="total")
    ax_loss.plot(iters, loss_log["collision"], lw=0.8, label="collision")
    ax_loss.plot(iters, loss_log["heading"], lw=0.8, label="heading")
    ax_loss.plot(iters, loss_log["goal_pos"], lw=0.8, label="goal_pos")
    ax_loss.legend(fontsize=8)
    ax_loss.set_title("Key loss components")
    ax_loss.set_xlabel("iter")
    ax_loss.grid(True, alpha=0.3)

    # Status bar
    ax_st = fig.add_subplot(gs[1, 0:2])
    ax_st.bar(iters, 1, color=status_colors, width=1.0)
    ax_st.set_yticks([])
    ax_st.set_xlabel("iter")
    ax_st.set_title("green=REACHED  red=COLLIDED  orange=TIMEOUT")

    # Final dist + min obs dist
    ax_fd = fig.add_subplot(gs[1, 2])
    ax_fd.plot(iters, final_ds, lw=0.8, color="#3498db")
    ax_fd.axhline(args.stop_radius, color="green", ls="--", lw=0.8)
    ax_fd.set_title("Final dist to goal")
    ax_fd.set_xlabel("iter")
    ax_fd.grid(True, alpha=0.3)

    ax_od = fig.add_subplot(gs[1, 3])
    ax_od.plot(iters, min_ods, lw=0.8, color="#e74c3c")
    ax_od.axhline(0, color="black", ls="--", lw=0.8)
    ax_od.set_title("Min obs clearance")
    ax_od.set_xlabel("iter")
    ax_od.grid(True, alpha=0.3)

    n_reached = sum(1 for s in status_log if s["reached"])
    n_collided = sum(1 for s in status_log if s["collided"])
    n_timeout = sum(1 for s in status_log if s["timeout"])
    fig.suptitle(
        f"Scene {args.scene_id}  |  "
        f"start=({start_pt[0]:.1f},{start_pt[1]:.1f})  "
        f"goal=({goal_pt[0]:.1f},{goal_pt[1]:.1f})  "
        f"dist={dist:.1f}m  offset={math.degrees(offset):.0f}°\n"
        f"REACHED: {n_reached}/{args.train_iters}  "
        f"COLLIDED: {n_collided}/{args.train_iters}  "
        f"TIMEOUT: {n_timeout}/{args.train_iters}",
        fontsize=13, fontweight="bold",
    )
    fig.savefig(out_dir / "summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_dir / 'summary.png'}")

    print(f"\nAll outputs in: {out_dir}/")
    print(f"  Reached: {n_reached}/{args.train_iters}  "
          f"Collided: {n_collided}/{args.train_iters}  "
          f"Timeout: {n_timeout}/{args.train_iters}")


if __name__ == "__main__":
    main()
