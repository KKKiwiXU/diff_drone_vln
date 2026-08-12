#!/usr/bin/env python3
"""
Narrow-corridor dataset generator for fine-tuning.

Generates scenes dominated by continuous, winding corridors built from
long wall segments.  The corridor is the main structure of each scene;
there are no random filler obstacles that would dilute it.

Corridor types (randomly mixed per scene):
  - Straight segment
  - L-turn  (90° bend)
  - S-curve (double bend)
  - Bottleneck (corridor narrows then widens)
  - Zigzag  (multiple sharp turns)

Output format is identical to generate_dataset.py (chunked .npz + index.json),
fully compatible with SceneDataset.

Usage:
    python generate_narrow_dataset.py --n-scenes 2000 --output-dir dataset_narrow
"""

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diff_phys_vln.path_planning import (
    build_occupancy_grid, astar, world_to_grid,
    grid_path_to_world, simplify_path_rdp,
    compute_path_length, interpolate_along_path,
)


def parse_args():
    p = argparse.ArgumentParser("Narrow-Corridor Dataset Generator")
    p.add_argument("--n-scenes", type=int, default=2000)
    p.add_argument("--output-dir", type=str, default="dataset_narrow")
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--arena-size", type=float, default=10.0)
    p.add_argument("--robot-width", type=float, default=0.5,
                   help="Robot body width (perpendicular to heading, metres)")
    p.add_argument("--robot-length", type=float, default=0.7,
                   help="Robot body length (along heading, metres)")
    p.add_argument("--grid-resolution", type=float, default=0.1)
    p.add_argument("--n-circles", type=int, default=25)
    p.add_argument("--n-rectangles", type=int, default=10)
    p.add_argument("--n-capsules", type=int, default=8)
    p.add_argument("--n-triangles", type=int, default=7)
    p.add_argument("--max-waypoints", type=int, default=300)
    p.add_argument("--segment-length", type=float, default=4.0)
    p.add_argument("--min-path-length", type=float, default=4.0)
    p.add_argument("--corridor-width-min", type=float, default=0.7,
                   help="Narrowest corridor gap (metres)")
    p.add_argument("--corridor-width-max", type=float, default=1.2,
                   help="Widest corridor gap (metres)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────
#  Corridor backbone generation — builds a polyline from chained
#  corridor "modules" (straight, turn, S-curve, zigzag, bottleneck).
# ─────────────────────────────────────────────────────────────────────

def _straight_segment(start, heading, length):
    """Straight corridor piece. Returns end_point, end_heading, [(p1,p2)...]."""
    dx = math.cos(heading) * length
    dy = math.sin(heading) * length
    end = (start[0] + dx, start[1] + dy)
    return end, heading, [(start, end)]


def _turn_segment(start, heading, radius, turn_angle):
    """Smooth circular arc turn. Returns end_point, end_heading, polyline."""
    n_pts = max(6, int(abs(turn_angle) / 0.15))
    pts = [start]
    sign = 1 if turn_angle > 0 else -1
    for i in range(1, n_pts + 1):
        a = heading + sign * turn_angle * (i / n_pts)
        step = radius * abs(turn_angle) / n_pts
        prev = pts[-1]
        mid_a = heading + sign * turn_angle * ((i - 0.5) / n_pts)
        pts.append((prev[0] + math.cos(mid_a) * step,
                     prev[1] + math.sin(mid_a) * step))
    end_heading = heading + turn_angle
    segments = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    return pts[-1], end_heading, segments


def _generate_backbone(rng, arena_size):
    """Chain random corridor modules to form a backbone polyline.

    Returns a list of (x, y) waypoints forming the corridor centre-line.
    """
    a = arena_size * 0.7
    start = (rng.uniform(-a * 0.5, a * 0.5),
             rng.uniform(-a * 0.5, a * 0.5))
    heading = rng.uniform(0, 2 * math.pi)

    all_pts = [start]
    pos = start

    module_types = ["straight", "turn", "s_curve", "zigzag", "bottleneck"]
    n_modules = rng.integers(3, 7)

    for _ in range(n_modules):
        mtype = rng.choice(module_types)

        if mtype == "straight":
            length = rng.uniform(2.0, 5.0)
            pos, heading, segs = _straight_segment(pos, heading, length)
            for _, p2 in segs:
                all_pts.append(p2)

        elif mtype == "turn":
            radius = rng.uniform(1.5, 3.0)
            angle = rng.uniform(0.5, 1.4) * rng.choice([-1, 1])
            pos, heading, segs = _turn_segment(pos, heading, radius, angle)
            for _, p2 in segs:
                all_pts.append(p2)

        elif mtype == "s_curve":
            radius = rng.uniform(1.5, 2.5)
            angle = rng.uniform(0.5, 1.0)
            sign = rng.choice([-1, 1])
            pos, heading, segs = _turn_segment(pos, heading, radius, angle * sign)
            for _, p2 in segs:
                all_pts.append(p2)
            pos, heading, segs = _turn_segment(pos, heading, radius, -angle * sign)
            for _, p2 in segs:
                all_pts.append(p2)

        elif mtype == "zigzag":
            for _ in range(rng.integers(2, 5)):
                length = rng.uniform(1.0, 2.5)
                pos, heading, segs = _straight_segment(pos, heading, length)
                for _, p2 in segs:
                    all_pts.append(p2)
                angle = rng.uniform(0.6, 1.2) * rng.choice([-1, 1])
                heading += angle

        elif mtype == "bottleneck":
            length = rng.uniform(2.0, 4.0)
            pos, heading, segs = _straight_segment(pos, heading, length)
            for _, p2 in segs:
                all_pts.append(p2)

        # Boundary check — if we've left the arena, stop adding modules
        if abs(pos[0]) > a or abs(pos[1]) > a:
            break

    return np.array(all_pts, dtype=np.float32)


def _clip_backbone_to_arena(backbone, arena_size):
    """Truncate backbone at the point it leaves the arena bounds."""
    limit = arena_size * 0.9
    clipped = [backbone[0]]
    for i in range(1, len(backbone)):
        x, y = backbone[i]
        if abs(x) > limit or abs(y) > limit:
            t_x = t_y = 1.0
            px, py = clipped[-1]
            dx, dy = x - px, y - py
            if abs(dx) > 1e-8 and abs(x) > limit:
                t_x = (limit * np.sign(x) - px) / dx
            if abs(dy) > 1e-8 and abs(y) > limit:
                t_y = (limit * np.sign(y) - py) / dy
            t = max(0, min(t_x, t_y))
            if t > 0.01:
                clipped.append((px + dx * t, py + dy * t))
            break
        clipped.append((x, y))
    return np.array(clipped, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────
#  Wall generation — place continuous walls on both sides of backbone
# ─────────────────────────────────────────────────────────────────────

def _build_corridor_walls(backbone, half_width, wall_thickness=0.3):
    """Place long rectangles along both sides of the backbone.

    Returns list of (cx, cy, hw, hh, angle) rectangle tuples.
    """
    rects = []
    n = len(backbone)
    if n < 2:
        return rects

    for i in range(n - 1):
        p0 = backbone[i]
        p1 = backbone[i + 1]
        seg = p1 - p0
        seg_len = np.linalg.norm(seg)
        if seg_len < 0.05:
            continue

        tangent = seg / seg_len
        normal = np.array([-tangent[1], tangent[0]])
        mid = (p0 + p1) / 2.0
        angle = math.atan2(tangent[1], tangent[0])

        hw = seg_len / 2.0 + 0.02  # slight overlap to avoid gaps
        hh = wall_thickness / 2.0

        for side in [1, -1]:
            offset = half_width + hh
            center = mid + normal * side * offset
            rects.append((float(center[0]), float(center[1]),
                          float(hw), float(hh), float(angle)))

    return rects


def _build_corridor_end_caps(backbone, half_width, wall_thickness=0.3):
    """Seal both ends of the corridor with a full-width wall."""
    caps = []
    if len(backbone) < 2:
        return caps

    for end_idx, next_idx in [(0, 1), (-1, -2)]:
        p = backbone[end_idx]
        seg = backbone[next_idx] - backbone[end_idx]
        seg_len = np.linalg.norm(seg)
        if seg_len < 0.01:
            continue
        tangent = seg / seg_len
        angle = math.atan2(tangent[1], tangent[0])

        seal_hw = half_width + wall_thickness
        caps.append((float(p[0]), float(p[1]),
                     float(seal_hw), float(wall_thickness / 2),
                     float(angle + math.pi / 2)))
    return caps


# ─────────────────────────────────────────────────────────────────────
#  Pack walls into fixed-size obstacle arrays
# ─────────────────────────────────────────────────────────────────────

def _pack_into_arrays(wall_rects, n_circles, n_rectangles, n_capsules, n_triangles):
    """Pack wall rectangles into the fixed-size obstacle arrays.

    Walls go into rectangles and capsules.  Circles and triangles stay empty.
    """
    circles = np.zeros((n_circles, 3), dtype=np.float32)
    rectangles = np.zeros((n_rectangles, 5), dtype=np.float32)
    capsules = np.zeros((n_capsules, 5), dtype=np.float32)
    triangles = np.zeros((n_triangles, 4), dtype=np.float32)

    # Fill rectangles first, overflow into capsules
    for i, w in enumerate(wall_rects):
        if i < n_rectangles:
            rectangles[i] = w
        elif i - n_rectangles < n_capsules:
            cx, cy, hw, hh, angle = w
            capsules[i - n_rectangles] = (cx, cy, hw, hh, angle)

    return circles, rectangles, capsules, triangles


# ─────────────────────────────────────────────────────────────────────
#  Scene generation worker
# ─────────────────────────────────────────────────────────────────────

def _sample_on_backbone(rng, backbone, frac_lo, frac_hi, grid, origin, res,
                        n_cells):
    """Pick a free point along the backbone between frac_lo and frac_hi."""
    bb_len = compute_path_length(backbone)
    for _ in range(50):
        d = rng.uniform(frac_lo, frac_hi) * bb_len
        pt = interpolate_along_path(backbone, d)
        x, y = float(pt[0]), float(pt[1])
        gi, gj = world_to_grid(x, y, origin, res, n_cells)
        if not grid[gi, gj]:
            return x, y
        # Jitter slightly if on-backbone point is blocked
        for r in [0.1, 0.2, 0.3]:
            for _ in range(10):
                jx = x + rng.uniform(-r, r)
                jy = y + rng.uniform(-r, r)
                ji, jj = world_to_grid(jx, jy, origin, res, n_cells)
                if not grid[ji, jj]:
                    return jx, jy
    return None, None


def try_generate_one_scene(args_tuple):
    """Worker: generate one narrow-corridor scene. Returns dict or None."""
    (seed, arena_size, robot_half_length, robot_half_width, grid_res,
     n_circ, n_rect, n_caps, n_tri, max_wp, min_path_len,
     cw_min, cw_max) = args_tuple

    rng = np.random.default_rng(seed)

    for _ in range(40):
        corridor_width = rng.uniform(cw_min, cw_max)
        half_w = corridor_width / 2.0
        wall_thick = rng.uniform(0.2, 0.5)

        backbone = _generate_backbone(rng, arena_size)
        backbone = _clip_backbone_to_arena(backbone, arena_size)
        if len(backbone) < 3:
            continue

        bb_len = compute_path_length(backbone)
        if bb_len < min_path_len * 1.2:
            continue

        wall_rects = _build_corridor_walls(backbone, half_w, wall_thick)
        end_caps = _build_corridor_end_caps(backbone, half_w, wall_thick)
        all_walls = wall_rects + end_caps

        if len(all_walls) < 4:
            continue

        circles, rectangles, capsules, triangles = _pack_into_arrays(
            all_walls, n_circ, n_rect, n_caps, n_tri)

        grid, origin, res = build_occupancy_grid(
            circles, rectangles, capsules, triangles,
            arena_size, robot_half_length, robot_half_width, grid_res)
        n_cells = grid.shape[0]

        # Start and goal both ON the backbone (inside the corridor)
        sx, sy = _sample_on_backbone(
            rng, backbone, 0.05, 0.40, grid, origin, res, n_cells)
        if sx is None:
            continue
        gx, gy = _sample_on_backbone(
            rng, backbone, 0.60, 0.95, grid, origin, res, n_cells)
        if gx is None:
            continue
        if math.hypot(sx - gx, sy - gy) < min_path_len * 0.3:
            continue

        si, sj = world_to_grid(sx, sy, origin, res, n_cells)
        gi, gj = world_to_grid(gx, gy, origin, res, n_cells)
        path_cells = astar(grid, (si, sj), (gi, gj))
        if path_cells is None:
            continue

        path_world = grid_path_to_world(path_cells, origin, res)
        path_simplified = simplify_path_rdp(path_world, epsilon=0.15,
                                           grid=grid, origin=origin,
                                           resolution=res)
        path_len = compute_path_length(path_simplified)
        if path_len < min_path_len:
            continue

        heading = rng.uniform(0, 2 * math.pi)
        margin = rng.uniform(0.1, 0.3)

        n_wp = len(path_simplified)
        path_padded = np.zeros((max_wp, 2), dtype=np.float32)
        actual_n = min(n_wp, max_wp)
        path_padded[:actual_n] = path_simplified[:actual_n]

        return {
            "circles": circles,
            "rectangles": rectangles,
            "capsules": capsules,
            "triangles": triangles,
            "start": np.array([sx, sy, heading], dtype=np.float32),
            "goal": np.array([gx, gy], dtype=np.float32),
            "margin": np.float32(margin),
            "path": path_padded,
            "path_n_waypoints": actual_n,
            "path_length": np.float32(path_len),
            "corridor_width": np.float32(corridor_width),
        }

    return None




# ─────────────────────────────────────────────────────────────────────
#  Main + I/O (identical format to generate_dataset.py)
# ─────────────────────────────────────────────────────────────────────

def _save_chunk(scenes_list, path, n_circ, n_rect, n_caps, n_tri, max_wp):
    n = len(scenes_list)
    data = {
        "circles": np.stack([s["circles"] for s in scenes_list]),
        "rectangles": np.stack([s["rectangles"] for s in scenes_list]),
        "capsules": np.stack([s["capsules"] for s in scenes_list]),
        "triangles": np.stack([s["triangles"] for s in scenes_list]),
        "starts": np.stack([s["start"] for s in scenes_list]),
        "goals": np.stack([s["goal"] for s in scenes_list]),
        "margins": np.array([s["margin"] for s in scenes_list]),
        "paths": np.stack([s["path"] for s in scenes_list]),
        "path_n_waypoints": np.array(
            [s["path_n_waypoints"] for s in scenes_list], dtype=np.int32),
        "path_lengths": np.array(
            [s["path_length"] for s in scenes_list], dtype=np.float32),
    }
    np.savez_compressed(str(path), **data)
    print(f"\n    chunk → {path}  ({n} scenes)")


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_workers = args.workers if args.workers > 0 else max(1, cpu_count() - 1)
    print(f"Generating {args.n_scenes} narrow-corridor scenes "
          f"with {n_workers} workers …")
    print(f"  corridor_width=[{args.corridor_width_min:.1f}, "
          f"{args.corridor_width_max:.1f}]m  "
          f"min_path_len={args.min_path_length}m")

    rng = np.random.default_rng(args.seed)
    half_l = args.robot_length / 2.0
    half_w = args.robot_width / 2.0
    base_args = (
        args.arena_size, half_l, half_w, args.grid_resolution,
        args.n_circles, args.n_rectangles, args.n_capsules,
        args.n_triangles, args.max_waypoints, args.min_path_length,
        args.corridor_width_min, args.corridor_width_max,
    )

    scenes = []
    chunk_files = []
    chunk_id = 0
    n_attempts = 0
    t0 = time.time()
    target = args.n_scenes
    batch = max(n_workers * 4, 64)

    with Pool(n_workers) as pool:
        while len(scenes) < target:
            seeds = [int(rng.integers(0, 2**31)) for _ in range(batch)]
            tasks = [(s, *base_args) for s in seeds]
            results = pool.map(try_generate_one_scene, tasks)
            n_attempts += batch

            for r in results:
                if r is not None:
                    scenes.append(r)
                    if len(scenes) >= target:
                        break

            while len(scenes) >= (chunk_id + 1) * args.chunk_size:
                start_i = chunk_id * args.chunk_size
                end_i = start_i + args.chunk_size
                chunk_name = f"chunk_{chunk_id:04d}.npz"
                _save_chunk(scenes[start_i:end_i], out / chunk_name,
                            args.n_circles, args.n_rectangles,
                            args.n_capsules, args.n_triangles,
                            args.max_waypoints)
                chunk_files.append(chunk_name)
                chunk_id += 1

            elapsed = time.time() - t0
            rate = len(scenes) / max(elapsed, 0.1)
            accept = len(scenes) / max(n_attempts, 1) * 100
            eta = (target - len(scenes)) / max(rate, 0.1)
            print(f"\r  {len(scenes)}/{target}  "
                  f"accept={accept:.1f}%  "
                  f"{rate:.0f} scenes/s  ETA {eta:.0f}s", end="", flush=True)

    if len(scenes) > chunk_id * args.chunk_size:
        start_i = chunk_id * args.chunk_size
        chunk_name = f"chunk_{chunk_id:04d}.npz"
        _save_chunk(scenes[start_i:], out / chunk_name,
                    args.n_circles, args.n_rectangles,
                    args.n_capsules, args.n_triangles,
                    args.max_waypoints)
        chunk_files.append(chunk_name)

    elapsed = time.time() - t0
    accept_rate = len(scenes) / max(n_attempts, 1) * 100
    print(f"\n  Done: {len(scenes)} scenes in {elapsed:.1f}s "
          f"(accept rate {accept_rate:.1f}%)")

    path_lengths = [s["path_length"] for s in scenes[:target]]
    corridor_widths = [s["corridor_width"] for s in scenes[:target]]
    seg_counts = [max(1, int(math.ceil(pl / args.segment_length)))
                  for pl in path_lengths]
    total_segments = sum(seg_counts)

    index = {
        "n_scenes": min(len(scenes), target),
        "chunk_size": args.chunk_size,
        "chunk_files": chunk_files,
        "arena_size": args.arena_size,
        "robot_width": args.robot_width,
        "robot_length": args.robot_length,
        "grid_resolution": args.grid_resolution,
        "n_circles": args.n_circles,
        "n_rectangles": args.n_rectangles,
        "n_capsules": args.n_capsules,
        "n_triangles": args.n_triangles,
        "max_waypoints": args.max_waypoints,
        "segment_length": args.segment_length,
        "total_segments": total_segments,
        "dataset_type": "narrow_corridor",
        "corridor_width_range": [args.corridor_width_min, args.corridor_width_max],
        "path_length_stats": {
            "mean": float(np.mean(path_lengths)),
            "std": float(np.std(path_lengths)),
            "min": float(np.min(path_lengths)),
            "max": float(np.max(path_lengths)),
            "median": float(np.median(path_lengths)),
        },
        "corridor_width_stats": {
            "mean": float(np.mean(corridor_widths)),
            "min": float(np.min(corridor_widths)),
            "max": float(np.max(corridor_widths)),
        },
    }
    with open(out / "index.json", "w") as f:
        json.dump(index, f, indent=2)

    print(f"  Path lengths: mean={index['path_length_stats']['mean']:.1f}m  "
          f"median={index['path_length_stats']['median']:.1f}m  "
          f"range=[{index['path_length_stats']['min']:.1f}, "
          f"{index['path_length_stats']['max']:.1f}]m")
    print(f"  Corridor width: mean={index['corridor_width_stats']['mean']:.2f}m  "
          f"range=[{index['corridor_width_stats']['min']:.2f}, "
          f"{index['corridor_width_stats']['max']:.2f}]m")
    print(f"  Total 4m-segments: {total_segments}")
    print(f"  Index → {out / 'index.json'}")


if __name__ == "__main__":
    main()
