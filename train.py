#!/usr/bin/env python3
"""
Training script for differentiable-physics VLN.

The training loop follows the same structure as DiffPhysDrone's
``main_cuda.py``:

  for each iteration:
      env.reset()
      for t in range(T):          # single compute-graph per rollout
          depth  = env.render(state)
          obs    = env.build_obs(state)
          v, w, h = policy(depth, obs, h)
          state  = kinematics.step(state, v, w, dt)
          record history …
      loss = composite_loss(histories)
      loss.backward()
      optim.step()

Temporal gradient decay is embedded inside the kinematics integrator,
so no explicit detach/truncation is needed.
"""

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DiffPhysVLNConfig
from model import PolicyNetwork
from kinematics import DifferentiableDiffDrive
from losses import DiffPhysVLNLoss
from sim_env import SimpleNavEnv
from visualize import AsyncVisualizer, VisJob


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Diff-Phys VLN Training")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-iters", type=int, default=50000)
    p.add_argument("--rollout-steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--grad-decay", type=float, default=0.4)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--save-steps", type=int, default=1000)
    p.add_argument("--robot-width", type=float, default=0.5,
                   help="Robot body width (perpendicular to heading, metres)")
    p.add_argument("--robot-length", type=float, default=0.7,
                   help="Robot body length (along heading, metres)")
    p.add_argument("--n-circles", type=int, default=25,
                   help="Number of circular obstacles per episode")
    p.add_argument("--n-rectangles", type=int, default=25,
                   help="Number of oriented rectangular obstacles per episode")
    p.add_argument("--n-capsules", type=int, default=25,
                   help="Number of capsule (stadium) obstacles per episode")
    p.add_argument("--n-triangles", type=int, default=25,
                   help="Number of equilateral triangle obstacles per episode")
    p.add_argument("--camera-height", type=float, default=0.5,
                   help="Height of the depth camera above ground (metres)")
    p.add_argument("--h-fov", type=float, default=None,
                   help="Horizontal FOV in radians (default: 2*atan(1.8) ≈ 122°)")
    p.add_argument("--v-fov", type=float, default=None,
                   help="Vertical FOV in radians (default: 2*atan(1.35) ≈ 107°)")
    p.add_argument("--obstacle-height", type=float, default=2.0,
                   help="Vertical extent of obstacles (metres)")
    p.add_argument("--time-window", type=int, default=30)
    p.add_argument("--coef-goal", type=float, default=1.0)
    p.add_argument("--coef-collision", type=float, default=2.0)
    p.add_argument("--coef-speed", type=float, default=0.5)
    p.add_argument("--coef-goal-pos", type=float, default=0.5)
    p.add_argument("--coef-stop", type=float, default=1.0)
    p.add_argument("--stop-radius", type=float, default=0.5,
                   help="Within this distance to goal, robot should stop")
    p.add_argument("--coef-smooth-v", type=float, default=0.01)
    p.add_argument("--coef-smooth-w", type=float, default=0.01)
    p.add_argument("--coef-w-mag", type=float, default=0.1,
                   help="Penalty on absolute angular velocity (discourages spinning)")
    p.add_argument("--coef-heading", type=float, default=0.3,
                   help="Heading alignment loss (penalises sin^2 of angle-to-goal error)")
    p.add_argument("--out-dir", type=str, default="runs/default",
                   help="Root output directory (checkpoints/, vis/, logs/, "
                        "profiler/, scene_log.jsonl all go here)")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--vis-interval", type=int, default=50,
                   help="Visualise every N iterations")
    p.add_argument("--no-compile", action="store_true",
                   help="Disable torch.compile (for debugging)")
    p.add_argument("--profile", action="store_true",
                   help="Run torch.profiler for the first few iterations")
    p.add_argument("--profile-iters", type=int, default=5,
                   help="Number of iterations to profile (after 3 warmup)")
    p.add_argument("--dataset-dir", type=str, nargs="+", default=None,
                   help="Pre-generated dataset directories (multiple for mixing)")
    p.add_argument("--dataset-mix-weights", type=float, nargs="+", default=None,
                   help="Sampling weights per dataset (default: uniform)")
    p.add_argument("--segment-length", type=float, default=8,
                   help="Path segment length in metres for dataset mode")
    p.add_argument("--collision-safe-margin", type=float, default=0.35,
                   help="Collision safe margin in metres")
    p.add_argument("--arena-size", type=float, default=17,
                   help="Arena size in metres")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Output directory layout ──
    out_dir = Path(args.out_dir)
    save_dir = out_dir / "checkpoints"
    vis_dir = out_dir / "vis"
    log_dir = out_dir / "logs"
    prof_dir = out_dir / "profiler"
    for d in [save_dir, vis_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Robot:  {args.robot_width}m × {args.robot_length}m")
    print(f"Output: {out_dir}  (checkpoints/ vis/ logs/)")
    print(f"Args:   {args}")

    # ── Tensorboard (optional) ──
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(log_dir))
    except ImportError:
        print("TensorBoard not available; scalar logging disabled.")

    # ── Dataset (optional, supports multiple dirs for mixing) ──
    scene_datasets = []
    dataset_rng = None
    if args.dataset_dir is not None:
        from diff_phys_vln.dataset import SceneDataset
        for ddir in args.dataset_dir:
            ds = SceneDataset(ddir, segment_length=args.segment_length,
                              device=device)
            scene_datasets.append(ds)
        dataset_rng = np.random.default_rng(42)

        if args.dataset_mix_weights is not None:
            assert len(args.dataset_mix_weights) == len(scene_datasets), \
                "--dataset-mix-weights must match number of --dataset-dir"
            w = np.array(args.dataset_mix_weights, dtype=np.float64)
        else:
            w = np.ones(len(scene_datasets), dtype=np.float64)
        dataset_mix_probs = w / w.sum()
        print(f"[Dataset] {len(scene_datasets)} dataset(s), "
              f"mix weights={dataset_mix_probs.tolist()}, "
              f"segment={args.segment_length}m")

    # ── Modules ──
    env = SimpleNavEnv(
        batch_size=args.batch_size,
        device=device,
        n_circles=args.n_circles,
        n_rectangles=args.n_rectangles,
        n_capsules=args.n_capsules,
        n_triangles=args.n_triangles,
        robot_width=args.robot_width,
        robot_length=args.robot_length,
        max_speed=args.max_v,
        camera_height=args.camera_height,
        **({"h_fov": args.h_fov} if args.h_fov is not None else {}),
        **({"v_fov": args.v_fov} if args.v_fov is not None else {}),
        obstacle_height=args.obstacle_height,
        arena_size=args.arena_size,
    )
    policy = PolicyNetwork(
        dim_obs=4,
        hidden_dim=192,
        max_v=args.max_v,
        max_w=args.max_w,
    ).to(device)
    kinematics = DifferentiableDiffDrive(grad_decay=args.grad_decay).to(device)
    criterion = DiffPhysVLNLoss(
        coef_goal=args.coef_goal,
        coef_collision=args.coef_collision,
        collision_safe_margin=args.collision_safe_margin,
        coef_speed=args.coef_speed,
        coef_goal_pos=args.coef_goal_pos,
        coef_stop=args.coef_stop,
        coef_smooth_v=args.coef_smooth_v,
        coef_smooth_w=args.coef_smooth_w,
        window=args.time_window,
        max_speed=args.max_v,
        stop_radius=args.stop_radius,
    ).to(device)

    # ── Resume (before compile, so load_state_dict sees the raw Module) ──
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        policy.load_state_dict(ckpt["policy"])
        print(f"Resumed from {args.resume}")

    optim = AdamW(policy.parameters(), lr=args.lr)
    sched = CosineAnnealingLR(optim, T_max=args.num_iters, eta_min=args.lr * 0.01)

    # ── TF32 for matmul (A100/A800/H100 etc.) ──
    torch.set_float32_matmul_precision("high")

    # ── torch.compile (after optimizer so param refs are already captured) ──
    # NOTE: "reduce-overhead" (CUDA Graphs) is incompatible with our BPTT
    # pattern — backward needs activations from all 150 forward calls but
    # CUDA Graphs reuse the same buffer each call.  "default" mode still
    # applies Inductor kernel fusion without CUDA Graphs.
    if not args.no_compile:
        compile_mode = "default"
        print(f"Compiling render_depth & policy with torch.compile (mode={compile_mode}) …")
        env.render_depth = torch.compile(env.render_depth, mode=compile_mode)
        policy = torch.compile(policy, mode=compile_mode)
        print("  ✓ Compilation will happen on first forward pass.")

    B = args.batch_size
    scaler_q: dict[str, list[float]] = defaultdict(list)

    # ── Async visualiser ──
    visualizer = AsyncVisualizer(output_dir=str(vis_dir))
    VIS_IDX = 0  # always pick sample 0 from the batch

    # ── Profiler setup ──
    profiler = None
    if args.profile:
        from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
        prof_dir.mkdir(parents=True, exist_ok=True)
        prof_wait = 2                       # skip first 2 iters (compile warmup)
        prof_warmup = 1                     # 1 warmup iter
        prof_active = args.profile_iters    # active tracing iters
        prof_total = prof_wait + prof_warmup + prof_active

        profiler = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(
                wait=prof_wait,
                warmup=prof_warmup,
                active=prof_active,
                repeat=1,
            ),
            on_trace_ready=tensorboard_trace_handler(str(prof_dir)),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        )
        profiler.__enter__()
        print(f"Profiler: wait={prof_wait}, warmup={prof_warmup}, "
              f"active={prof_active} → traces in {prof_dir}/")
        # Override num_iters so we don't train forever in profile mode
        args.num_iters = min(args.num_iters, prof_total)
        print(f"  (limiting to {args.num_iters} iters for profiling)")

    # ── Scene log (JSONL, split every 100 iters) for per-case debugging ──
    scene_log_dir = out_dir / "scene_log"
    scene_log_dir.mkdir(parents=True, exist_ok=True)
    SCENE_LOG_CHUNK = 100
    scene_log_f = None
    scene_log_cur_chunk = -1
    print(f"Scene log → {scene_log_dir}/  (chunked every {SCENE_LOG_CHUNK} iters)")

    # ── Training loop ──
    pbar = tqdm(range(args.num_iters), ncols=100)
    for it in pbar:
        batch_meta: dict = {}  # per-iter metadata for the scene log
        if scene_datasets:
            ds_idx = int(dataset_rng.choice(len(scene_datasets),
                                            p=dataset_mix_probs))
            batch_data = scene_datasets[ds_idx].sample_batch(
                args.batch_size, dataset_rng)
            env.reset_from_data(batch_data)
            batch_meta["dataset_idx"] = ds_idx
            batch_meta["scene_ids"] = batch_data["scene_ids"]
            batch_meta["seg_start_d"] = batch_data["seg_start_d"]
            batch_meta["seg_end_d"] = batch_data["seg_end_d"]
        else:
            env.reset()
            batch_meta["dataset_idx"] = None
            batch_meta["scene_ids"] = None

        state = env.state.clone()  # (B, 3)
        batch_meta["starts"] = env.state[:, :2].tolist()
        batch_meta["goals"] = env.goal.tolist()
        h = None

        v_history = []
        target_v_history = []
        obs_dist_history = []
        goal_dist_history = []
        heading_align_history = []
        v_seq = []
        w_seq = []
        state_history = [state]    # record trajectory for vis

        for t in range(args.rollout_steps):
            depth = env.render_depth(state)                # (B, 1, 12, 16) inverse depth
            depth = depth + torch.randn_like(depth) * 0.02 # sensor noise
            obs = env.build_obs(state)                     # (B, 4)
            v_k, w_k, h = policy(depth, obs, h)            # policy forward

            ctl_dt = random.normalvariate(args.dt, args.dt * 0.1)
            state = kinematics(state, v_k, w_k, ctl_dt)   # differentiable step

            # Actual velocity in global frame
            theta = state[:, 2:3]
            vx = v_k * torch.cos(theta)
            vy = v_k * torch.sin(theta)
            vel_global = torch.cat([vx, vy], dim=-1)       # (B, 2)

            target_vel = env.target_velocity(state)         # (B, 2)
            obs_d = env.compute_obstacle_distances(state)   # (B,)
            goal_d = (env.goal - state[:, :2]).norm(p=2, dim=-1)  # (B,)

            heading_align = obs[:, 0] / obs[:, 2].clamp(min=1e-3)  # cos(angle_to_goal)

            v_history.append(vel_global)
            target_v_history.append(target_vel)
            obs_dist_history.append(obs_d)
            goal_dist_history.append(goal_d)
            heading_align_history.append(heading_align)
            v_seq.append(v_k)
            w_seq.append(w_k)
            state_history.append(state)

        # Stack histories: (T, B, ...)
        v_hist = torch.stack(v_history, dim=0)
        tv_hist = torch.stack(target_v_history, dim=0)
        od_hist = torch.stack(obs_dist_history, dim=0)
        gd_hist = torch.stack(goal_dist_history, dim=0)
        ha_hist = torch.stack(heading_align_history, dim=0)
        vs = torch.stack(v_seq, dim=0)
        ws = torch.stack(w_seq, dim=0)

        losses = criterion(v_hist, tv_hist, od_hist, vs, ws, gd_hist, ha_hist)

        # ── Extra losses (computed outside DiffPhysVLNLoss) ──
        sh = torch.stack(state_history[1:], dim=0)   # (T, B, 3)
        theta = sh[:, :, 2]                           # (T, B)
        dx_g = env.goal[None, :, 0] - sh[:, :, 0]   # (T, B)
        dy_g = env.goal[None, :, 1] - sh[:, :, 1]
        dist_g = (dx_g.pow(2) + dy_g.pow(2) + 1e-4).sqrt()

        # 1. Heading alignment: 1 - cos(error).
        #    cos(error) = dot(heading_dir, goal_dir) / dist
        #    Single minimum at 0° (loss=0), maximum at 180° (loss=2).
        cos_err = (torch.cos(theta) * dx_g + torch.sin(theta) * dy_g) / dist_g
        l_heading = (1.0 - cos_err).mean()

        # 2. Angular velocity penalty, scaled down when heading is misaligned.
        #    cos_err ∈ [-1, 1]; gate = clamp(cos_err, 0, 1) so penalty only
        #    applies when roughly facing the goal (no penalty while turning).
        w_gate = cos_err.detach().clamp(min=0.0)  # (T, B)
        l_w_mag = (w_gate * ws[:, :, 0].pow(2)).mean()

        loss = (losses["total"]
                + args.coef_w_mag * l_w_mag
                + args.coef_heading * l_heading)

        if torch.isnan(loss):
            print("NaN loss – exiting.")
            sys.exit(1)

        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
        optim.step()
        sched.step()

        # ── Logging ──
        with torch.no_grad():
            final_dist = gd_hist[-1]                                  # (B,)
            no_collision = (od_hist > 0).all(dim=0)                   # (B,) all T steps clean
            reached_goal = final_dist < args.stop_radius              # (B,) close to goal at end
            full_success = (no_collision & reached_goal).float().mean()
            reach_rate = reached_goal.float().mean()
            coll_free_rate = no_collision.float().mean()
            avg_final_dist = final_dist.mean()

            min_obs_dist = od_hist.min(dim=0).values                  # (B,)

            # ── Write scene log (JSONL) ──
            batch_meta["iter"] = it
            batch_meta["per_sample"] = {
                "final_dist": final_dist.tolist(),
                "reached_goal": reached_goal.tolist(),
                "no_collision": no_collision.tolist(),
                "success": (no_collision & reached_goal).tolist(),
                "min_obs_dist": min_obs_dist.tolist(),
            }
            batch_meta["summary"] = {
                "loss": float(loss),
                "reach_rate": float(reach_rate),
                "coll_free_rate": float(coll_free_rate),
                "success_rate": float(full_success),
                "avg_final_dist": float(avg_final_dist),
            }
            chunk_idx = it // SCENE_LOG_CHUNK
            if chunk_idx != scene_log_cur_chunk:
                if scene_log_f is not None:
                    scene_log_f.close()
                lo = chunk_idx * SCENE_LOG_CHUNK
                hi = lo + SCENE_LOG_CHUNK - 1
                scene_log_f = open(
                    scene_log_dir / f"iter_{lo:06d}_{hi:06d}.jsonl", "a")
                scene_log_cur_chunk = chunk_idx
            scene_log_f.write(json.dumps(batch_meta, ensure_ascii=False) + "\n")
            if (it + 1) % 25 == 0:
                scene_log_f.flush()

            for k, v in losses.items():
                scaler_q[k].append(float(v))
            scaler_q["w_mag"].append(float(l_w_mag))
            scaler_q["heading"].append(float(l_heading))
            scaler_q["reach"].append(float(reach_rate))
            scaler_q["coll_free"].append(float(coll_free_rate))
            scaler_q["success"].append(float(full_success))
            scaler_q["final_dist"].append(float(avg_final_dist))

        pbar.set_description(
            f"L={loss:.3f} pos={losses['goal_pos']:.2f} "
            f"coll={losses['collision']:.2f} "
            f"w={l_w_mag:.3f} hdg={l_heading:.3f} "
            f"reach={reach_rate:.2f} safe={coll_free_rate:.2f} "
            f"suc={full_success:.2f} d={avg_final_dist:.1f}"
        )

        if writer and (it + 1) % 25 == 0:
            for k, vals in scaler_q.items():
                writer.add_scalar(k, sum(vals) / len(vals), it + 1)
            scaler_q.clear()
            writer.flush()

        # ── Async visualisation (sample VIS_IDX from batch) ──
        if (it + 1) % args.vis_interval == 0:
            with torch.no_grad():
                sh = torch.stack(state_history, dim=0)  # (T+1, B, 3)
                vis_scene_id = (batch_meta["scene_ids"][VIS_IDX]
                                if batch_meta.get("scene_ids") else None)
                visualizer.submit(VisJob(
                    iteration=it + 1,
                    trajectory=sh[:, VIS_IDX].cpu().numpy(),
                    circles=env.circles[VIS_IDX].cpu().numpy(),
                    rectangles=env.rectangles[VIS_IDX].cpu().numpy(),
                    capsules=env.capsules[VIS_IDX].cpu().numpy(),
                    triangles=env.triangles[VIS_IDX].cpu().numpy(),
                    goal=env.goal[VIS_IDX].cpu().numpy(),
                    arena_size=env.arena_size,
                    robot_width=env.robot_width,
                    robot_length=env.robot_length,
                    v_seq=vs[:, VIS_IDX, 0].cpu().numpy(),
                    w_seq=ws[:, VIS_IDX, 0].cpu().numpy(),
                    obs_dist=od_hist[:, VIS_IDX].cpu().numpy(),
                    dt=args.dt,
                    scene_id=vis_scene_id,
                    batch_idx=VIS_IDX,
                    start_pos=env.state[VIS_IDX, :2].cpu().numpy(),
                    final_dist=float(final_dist[VIS_IDX]),
                    collided=bool(~no_collision[VIS_IDX]),
                ))

        if (it + 1) % args.save_steps == 0:
            raw_policy = getattr(policy, "_orig_mod", policy)
            ckpt_path = save_dir / f"policy_{it + 1:06d}.pth"
            torch.save({"policy": raw_policy.state_dict(), "iter": it + 1}, ckpt_path)
            print(f"\n  → Saved checkpoint: {ckpt_path}")

        # ── Profiler step ──
        if profiler is not None:
            profiler.step()

    # ── Profiler summary ──
    if profiler is not None:
        profiler.__exit__(None, None, None)
        print("\n" + "=" * 80)
        print("PROFILER SUMMARY  (top 30 CUDA ops by total CUDA time)")
        print("=" * 80)
        print(profiler.key_averages().table(
            sort_by="cuda_time_total", row_limit=30,
        ))
        print("\n" + "=" * 80)
        print("PROFILER SUMMARY  (top 20 ops by CPU time, grouped by input shape)")
        print("=" * 80)
        print(profiler.key_averages(group_by_input_shape=True).table(
            sort_by="cpu_time_total", row_limit=20,
        ))
        print(f"\nTraces saved to: {prof_dir}/")
        print("Open with:  tensorboard --logdir " + str(prof_dir))
    else:
        # Normal training: save final model
        raw_policy = getattr(policy, "_orig_mod", policy)
        final_path = save_dir / "policy_final.pth"
        torch.save({"policy": raw_policy.state_dict(), "iter": args.num_iters}, final_path)
        print(f"Training complete. Final model: {final_path}")

    if scene_log_f is not None:
        scene_log_f.close()
    print(f"Scene log saved to {scene_log_dir}/")
    visualizer.close()
    if writer:
        writer.close()


if __name__ == "__main__":
    """
    clear && python train.py --num-iters 10000 --out-dir runs/rect --vis-interval 100 --dataset-dir rect-dataset-common
    """
    main()
