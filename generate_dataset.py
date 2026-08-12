#!/usr/bin/env python3
"""
Offline dataset generator: random scenes validated with A* path planning.

For each scene, random obstacles are placed, an A* path is found from
start to goal on a collision-inflated occupancy grid.  Valid scenes
(with reachable paths) are saved in chunked .npz files + a JSON index.

Usage:
    python generate_dataset.py --n-scenes 100000 --output-dir dataset
    python generate_dataset.py --n-scenes 1000 --output-dir dataset_small --workers 8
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
    compute_path_length, split_path_into_segments,
)


def parse_args():
    p = argparse.ArgumentParser("Scene Dataset Generator")
    p.add_argument("--n-scenes", type=int, default=100_000)
    p.add_argument("--output-dir", type=str, default="dataset")
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--arena-size", type=float, default=17)
    p.add_argument("--robot-width", type=float, default=0.5,
                   help="Robot body width (perpendicular to heading, metres)")
    p.add_argument("--robot-length", type=float, default=0.7,
                   help="Robot body length (along heading, metres)")
    p.add_argument("--grid-resolution", type=float, default=0.1)
    p.add_argument("--n-circles", type=int, default=25)
    p.add_argument("--n-rectangles", type=int, default=25)
    p.add_argument("--n-capsules", type=int, default=25)
    p.add_argument("--n-triangles", type=int, default=25)
    p.add_argument("--max-waypoints", type=int, default=500,
                   help="Max waypoints per path (for array padding)")
    p.add_argument("--segment-length", type=float, default=4.0)
    p.add_argument("--min-start-goal-dist", type=float, default=5.0)
    p.add_argument("--workers", type=int, default=0,
                   help="Number of parallel workers (0 = auto)")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def generate_obstacles(rng, arena_size, n_circles, n_rectangles,
                       n_capsules, n_triangles):
    a = arena_size
    circles = np.zeros((n_circles, 3), dtype=np.float32)
    for i in range(n_circles):
        circles[i, 0] = (rng.random() - 0.5) * a * 2
        circles[i, 1] = (rng.random() - 0.5) * a * 2
        circles[i, 2] = rng.random() * 0.5 + 0.2

    rectangles = np.zeros((n_rectangles, 5), dtype=np.float32)
    for i in range(n_rectangles):
        rectangles[i, 0] = (rng.random() - 0.5) * a * 2
        rectangles[i, 1] = (rng.random() - 0.5) * a * 2
        rectangles[i, 2] = rng.random() * 1.2 + 0.3
        rectangles[i, 3] = rng.random() * 0.45 + 0.15
        rectangles[i, 4] = rng.random() * math.pi

    capsules = np.zeros((n_capsules, 5), dtype=np.float32)
    for i in range(n_capsules):
        capsules[i, 0] = (rng.random() - 0.5) * a * 2
        capsules[i, 1] = (rng.random() - 0.5) * a * 2
        capsules[i, 2] = rng.random() * 1.5 + 0.5
        capsules[i, 3] = rng.random() * 0.25 + 0.15
        capsules[i, 4] = rng.random() * math.pi

    base_angles = np.array([math.pi / 2,
                            math.pi / 2 + 2 * math.pi / 3,
                            math.pi / 2 + 4 * math.pi / 3])
    triangles = np.zeros((n_triangles, 4), dtype=np.float32)
    for i in range(n_triangles):
        triangles[i, 0] = (rng.random() - 0.5) * a * 2
        triangles[i, 1] = (rng.random() - 0.5) * a * 2
        triangles[i, 2] = rng.random() * 0.8 + 0.3
        triangles[i, 3] = rng.random() * 2 * math.pi

    return circles, rectangles, capsules, triangles


def sample_free_position(rng, grid, origin, resolution, n_cells,
                         arena_size, max_attempts=500):
    """Sample a random (x, y) that's in free space on the grid."""
    a = arena_size
    for _ in range(max_attempts):
        x = (rng.random() - 0.5) * a * 1.6
        y = (rng.random() - 0.5) * a * 1.6
        gi, gj = world_to_grid(x, y, origin, resolution, n_cells)
        if not grid[gi, gj]:
            return x, y
    return None, None


def try_generate_one_scene(args_tuple):
    """Worker function: generate one valid scene.  Returns dict or None."""
    import time as _time
    import sys as _sys

    (seed, arena_size, robot_half_length, robot_half_width, grid_res,
     n_circ, n_rect, n_caps, n_tri, max_wp, min_sg_dist) = args_tuple

    # print(f"[seed={seed}] worker start", file=_sys.stderr, flush=True)

    rng = np.random.default_rng(seed)
    max_scene_attempts = 20

    for attempt in range(max_scene_attempts):
        # print(f"[seed={seed}] attempt {attempt}: generating obstacles...",
        #       file=_sys.stderr, flush=True)
        circles, rectangles, capsules, triangles = generate_obstacles(
            rng, arena_size, n_circ, n_rect, n_caps, n_tri)

        # print(f"[seed={seed}] attempt {attempt}: building occupancy grid...",
        #       file=_sys.stderr, flush=True)
        t0 = _time.monotonic()
        grid, origin, res = build_occupancy_grid(
            circles, rectangles, capsules, triangles,
            arena_size, robot_half_length, robot_half_width, grid_res)
        t_grid = _time.monotonic() - t0
        n_cells = grid.shape[0]
        occ_pct = grid.sum() / grid.size * 100
        # print(f"[seed={seed}] attempt {attempt}: grid done in {t_grid:.3f}s, "
        #       f"occ={occ_pct:.1f}%, n_cells={n_cells}",
        #       file=_sys.stderr, flush=True)

        if occ_pct > 95:
            # print(f"[seed={seed}] attempt {attempt}: REJECT grid_full",
            #       file=_sys.stderr, flush=True)
            continue

        # print(f"[seed={seed}] attempt {attempt}: sampling start position...",
        #       file=_sys.stderr, flush=True)
        sx, sy = sample_free_position(rng, grid, origin, res, n_cells, arena_size)
        if sx is None:
            # print(f"[seed={seed}] attempt {attempt}: REJECT no_start",
            #       file=_sys.stderr, flush=True)
            continue

        # print(f"[seed={seed}] attempt {attempt}: start=({sx:.2f},{sy:.2f}), "
        #       f"sampling goal...", file=_sys.stderr, flush=True)
        gx, gy = None, None
        for _ in range(100):
            gx, gy = sample_free_position(rng, grid, origin, res, n_cells, arena_size)
            if gx is not None and math.hypot(sx - gx, sy - gy) > min_sg_dist:
                break
        if gx is None or math.hypot(sx - gx, sy - gy) <= min_sg_dist:
            # print(f"[seed={seed}] attempt {attempt}: REJECT no_goal "
            #       f"(dist={math.hypot(sx-(gx or 0), sy-(gy or 0)):.2f} need>{min_sg_dist})",
            #       file=_sys.stderr, flush=True)
            continue

        # print(f"[seed={seed}] attempt {attempt}: goal=({gx:.2f},{gy:.2f}), "
        #       f"running A*...", file=_sys.stderr, flush=True)
        si, sj = world_to_grid(sx, sy, origin, res, n_cells)
        gi, gj = world_to_grid(gx, gy, origin, res, n_cells)

        t0 = _time.monotonic()
        path_cells = astar(grid, (si, sj), (gi, gj))
        t_astar = _time.monotonic() - t0
        if path_cells is None:
            # print(f"[seed={seed}] attempt {attempt}: REJECT no_astar "
            #       f"(took {t_astar:.3f}s)", file=_sys.stderr, flush=True)
            continue

        # print(f"[seed={seed}] attempt {attempt}: A* done in {t_astar:.3f}s, "
        #       f"{len(path_cells)} cells. Running RDP...",
        #       file=_sys.stderr, flush=True)
        path_world = grid_path_to_world(path_cells, origin, res)
        t0 = _time.monotonic()
        path_simplified = simplify_path_rdp(path_world, epsilon=0.15,
                                           grid=grid, origin=origin,
                                           resolution=res)
        t_rdp = _time.monotonic() - t0
        path_len = compute_path_length(path_simplified)
        # print(f"[seed={seed}] attempt {attempt}: RDP done in {t_rdp:.3f}s, "
        #       f"{len(path_simplified)} pts, plen={path_len:.2f}m",
        #       file=_sys.stderr, flush=True)

        if path_len < 1.0:
            # print(f"[seed={seed}] attempt {attempt}: REJECT short_path",
            #       file=_sys.stderr, flush=True)
            continue

        # print(f"[seed={seed}] attempt {attempt}: SUCCESS",
        #       file=_sys.stderr, flush=True)

        heading = math.atan2(gy - sy, gx - sx)
        margin = rng.random() * 0.2 + 0.1

        # Pad path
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
        }

    # print(f"[seed={seed}] ALL {max_scene_attempts} attempts failed",
    #       file=_sys.stderr, flush=True)
    return None


def main():
    args = parse_args()
    half_l = args.robot_length / 2.0
    half_w = args.robot_width / 2.0
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_workers = args.workers if args.workers > 0 else max(1, cpu_count() - 1)
    print(f"Generating {args.n_scenes} scenes with {n_workers} workers …")
    print(f"  robot={args.robot_width}m×{args.robot_length}m "
          f"(inflate={math.sqrt(half_l**2+half_w**2):.3f}m)")
    print(f"  arena={args.arena_size}  obstacles="
          f"{args.n_circles}c/{args.n_rectangles}r/"
          f"{args.n_capsules}k/{args.n_triangles}t  "
          f"grid_res={args.grid_resolution}m")

    rng = np.random.default_rng(args.seed)
    base_args = (
        args.arena_size, half_l, half_w, args.grid_resolution,
        args.n_circles, args.n_rectangles, args.n_capsules,
        args.n_triangles, args.max_waypoints, args.min_start_goal_dist,
    )

    scenes = []
    chunk_files = []
    chunk_id = 0
    n_attempts = 0
    t0 = time.time()

    target = args.n_scenes
    batch = max(n_workers * 4, 128)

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

            # Save completed chunks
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

    # Save remaining partial chunk
    if len(scenes) > chunk_id * args.chunk_size:
        start_i = chunk_id * args.chunk_size
        chunk_name = f"chunk_{chunk_id:04d}.npz"
        _save_chunk(scenes[start_i:], out / chunk_name,
                    args.n_circles, args.n_rectangles,
                    args.n_capsules, args.n_triangles,
                    args.max_waypoints)
        chunk_files.append(chunk_name)

    elapsed = time.time() - t0
    print(f"\n  Done: {len(scenes)} scenes in {elapsed:.1f}s "
          f"(accept rate {len(scenes)/n_attempts*100:.1f}%)")

    # Path length stats
    path_lengths = [s["path_length"] for s in scenes[:target]]
    seg_counts = [max(1, int(math.ceil(pl / args.segment_length)))
                  for pl in path_lengths]
    total_segments = sum(seg_counts)

    # Save index
    index = {
        "n_scenes": target,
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
        "path_length_stats": {
            "mean": float(np.mean(path_lengths)),
            "std": float(np.std(path_lengths)),
            "min": float(np.min(path_lengths)),
            "max": float(np.max(path_lengths)),
            "median": float(np.median(path_lengths)),
        },
    }
    with open(out / "index.json", "w") as f:
        json.dump(index, f, indent=2)

    print(f"  Path lengths: mean={index['path_length_stats']['mean']:.1f}m  "
          f"median={index['path_length_stats']['median']:.1f}m  "
          f"range=[{index['path_length_stats']['min']:.1f}, "
          f"{index['path_length_stats']['max']:.1f}]m")
    print(f"  Total 4m-segments: {total_segments} "
          f"(avg {total_segments/target:.1f} per scene)")
    print(f"  Index → {out / 'index.json'}")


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


if __name__ == "__main__":
    """
    python generate_dataset.py --n-scenes 100000 --output-dir common-dataset --n-rectangles 25 --n-capsules 25 --n-triangles 25 --workers 50
    """
    main()
