#!/usr/bin/env python3
"""
Closed-loop evaluation of the diff-phys VLN policy on an InfiniGen scene.

Loads a USD scene (CPU only via pxr), builds a BEV occupancy grid, runs
A* for path planning, and simulates depth via **3D perspective raycasting**
— using the same inverse-depth + max-pool representation as training.

The 3D raycasting uses a pinhole camera model matching sim_env.py:
  - Render at 48×64 (W=64, H=48) with horizontal & vertical FOV
  - Camera at camera_height, obstacles from floor to obstacle_height
  - Inverse depth: 3.0 / clip(d, 0.3, 24) - 0.6
  - Max-pool from 48×64 to 12×16

Usage (activate IsaacSim conda env):
    python eval_isaacsim.py --headless [options]
    python eval_isaacsim.py --headless --keep-rooms list   # print available rooms
"""

import argparse
import math
import os
import sys
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════
#  CLI  (parsed early so --headless is available before heavy imports)
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser("Diff-Phys VLN Evaluation")
    p.add_argument("--scene", default="/home/kiwixu/project/data/seed_0195/"
                   "omniverse/export_scene.blend/export_scene.usdc")
    p.add_argument("--checkpoint",
                   default="checkpoints_diffphys/policy_005000.pth")
    p.add_argument("--output-dir", default="eval_output")
    p.add_argument("--num-episodes", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--robot-radius", type=float, default=0.3)
    p.add_argument("--planning-radius", type=float, default=0.6,
                   help="Inflated radius for A* passability check")
    p.add_argument("--robot-height", type=float, default=1.2)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--grid-resolution", type=float, default=0.15)
    p.add_argument("--goal-tolerance", type=float, default=0.5)
    p.add_argument("--render-w", type=int, default=64,
                   help="3D depth render width (before 4× max-pool)")
    p.add_argument("--render-h", type=int, default=48,
                   help="3D depth render height (before 4× max-pool)")
    p.add_argument("--camera-height", type=float, default=0.5,
                   help="Camera height above floor (metres, matches training)")
    p.add_argument("--obstacle-height", type=float, default=None,
                   help="Obstacle vertical extent in metres (default: "
                        "auto from scene bounds, training uses 2.0)")
    p.add_argument("--fov", type=float, default=None,
                   help="Horizontal FOV in radians "
                        "(default: 2*atan(1.8) ≈ 122° matching training)")
    p.add_argument("--v-fov", type=float, default=None,
                   help="Vertical FOV in radians "
                        "(default: 2*atan(1.35) ≈ 107° matching training)")
    p.add_argument("--max-depth", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-path-length", type=float, default=3.0)
    p.add_argument("--min-wall-dist", type=float, default=0.6,
                   help="Min distance from walls for sampled positions")
    p.add_argument("--num-waypoints", type=int, default=4,
                   help="Number of random waypoints per episode "
                        "(chained via A* for longer paths)")
    p.add_argument("--segment-length", type=float, default=4.0,
                   help="Lookahead distance along path for moving waypoint")
    p.add_argument("--keep-rooms", type=str, default=None,
                   help="Comma-separated room keywords to keep. "
                        "Use 'list' to print room names and exit. "
                        "Default: load ALL rooms.")
    p.add_argument("--headless", action="store_true",
                   help="Run IsaacSim in headless mode (no GUI)")
    p.add_argument("--hide-keywords", type=str,
                   default="floor,ceiling,door,window,glass",
                   help="Comma-separated keywords; prims whose name contains "
                        "any keyword are hidden before BEV grid building "
                        "(removes floor/ceiling from occupancy)")
    return p.parse_args()


# ── Parse args first, then init IsaacSim before pxr imports ──────────
args = parse_args()

from isaacsim import SimulationApp
sim_app = SimulationApp({"headless": args.headless, "width": 640, "height": 480})

import json
import numpy as np
import torch
import torch.nn.functional as F
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.transforms import Affine2D

PROJ_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJ_ROOT)
from diff_phys_vln.model import PolicyNetwork

from pxr import Gf, Usd, UsdGeom


# ══════════════════════════════════════════════════════════════════════
#  1. Load USD scene
# ══════════════════════════════════════════════════════════════════════

def load_scene(scene_path: str, keep_rooms_str=None):
    """Open the USDC stage with pxr, optionally prune rooms."""
    abs_path = os.path.abspath(scene_path)
    print(f"[Scene] Opening {abs_path}  (CPU only, no GPU renderer)")
    stage = Usd.Stage.Open(abs_path)
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {abs_path}")

    root = None
    for p in stage.GetPseudoRoot().GetChildren():
        if p.GetName() in ("Environment", "World", "Root"):
            root = p
            break
    if root is None:
        children = [p.GetName() for p in stage.GetPseudoRoot().GetChildren()]
        print(f"[Scene] No 'Environment' prim. Top prims: {children}")
        if children:
            root = stage.GetPseudoRoot().GetChildren()[0]
            print(f"[Scene] Using '{root.GetName()}' as root")
        else:
            root = stage.GetPseudoRoot()

    root_path = root.GetPath().pathString
    print(f"[Scene] Root prim: {root_path}")

    room_names = {c.GetName(): c.GetPath().pathString
                  for c in root.GetChildren()}
    print(f"[Scene] {len(room_names)} top-level groups: "
          f"{list(room_names.keys())}")

    if keep_rooms_str == "list":
        print("\nAvailable rooms / top-level prims:")
        for n, p in sorted(room_names.items()):
            print(f"   {n}  →  {p}")
        sys.exit(0)

    if keep_rooms_str is not None:
        keep_kws = [k.strip().lower() for k in keep_rooms_str.split(",")]
        removed = 0
        for name, path in list(room_names.items()):
            if not any(kw in name.lower() for kw in keep_kws):
                stage.RemovePrim(path)
                removed += 1
        print(f"[Scene] Removed {removed} rooms (kept: {keep_kws})")
    else:
        print(f"[Scene] Loading ALL {len(room_names)} rooms")

    print("[Scene] Loaded OK")
    return stage, root_path


def compute_bounds(stage, root_path):
    """AABB of the whole scene; estimate floor_z."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    root = stage.GetPrimAtPath(root_path)
    r = cache.ComputeWorldBound(root).ComputeAlignedRange()
    mn, mx = np.array(r.GetMin()), np.array(r.GetMax())
    print(f"[Bounds] min={mn}  max={mx}")
    return {"min": mn, "max": mx, "floor_z": float(mn[2])}


def hide_prims_by_keywords(stage, root_path, keywords):
    """Hide prims whose name contains any of the given keywords.
    Returns list of hidden prims (so they can be restored later)."""
    root = stage.GetPrimAtPath(root_path)
    hidden = []
    for prim in Usd.PrimRange(root):
        name = prim.GetName().lower()
        if any(kw in name for kw in keywords):
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(prim)
    print(f"[Hide] {len(hidden)} prims hidden by keywords {keywords}")
    if hidden[:10]:
        for p in hidden[:10]:
            print(f"       {p.GetPath()}")
        if len(hidden) > 10:
            print(f"       ... and {len(hidden) - 10} more")
    return hidden


def restore_prims(prims):
    """Restore visibility of previously hidden prims."""
    for prim in prims:
        UsdGeom.Imageable(prim).MakeVisible()
    print(f"[Restore] {len(prims)} prims made visible again")


# ══════════════════════════════════════════════════════════════════════
#  2. BEV occupancy grid
# ══════════════════════════════════════════════════════════════════════

class BEVGrid:
    UNKNOWN, FREE, OBSTACLE = 0, 1, 2

    def __init__(self, bounds, res, robot_height, inflate_radius):
        self.res = res
        pad = 0.5
        self.xmin = bounds["min"][0] - pad
        self.xmax = bounds["max"][0] + pad
        self.ymin = bounds["min"][1] - pad
        self.ymax = bounds["max"][1] + pad
        self.floor_z = bounds["floor_z"]
        self.robot_height = robot_height
        self.inflate_radius = inflate_radius
        self.W = int(math.ceil((self.xmax - self.xmin) / res))
        self.H = int(math.ceil((self.ymax - self.ymin) / res))
        self.grid = np.full((self.H, self.W), self.UNKNOWN, np.uint8)
        print(f"[BEV] Grid {self.W}x{self.H}  res={res}m  "
              f"inflate_r={inflate_radius}m")

    def w2g(self, x, y):
        gx = int((x - self.xmin) / self.res)
        gy = int((y - self.ymin) / self.res)
        return (np.clip(gx, 0, self.W - 1),
                np.clip(gy, 0, self.H - 1))

    def g2w(self, gx, gy):
        return (self.xmin + (gx + 0.5) * self.res,
                self.ymin + (gy + 0.5) * self.res)

    def build(self, stage, root_path):
        """Rasterise obstacles: AABB for compact meshes, vertices for large ones."""
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "render"])
        xf_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        root = stage.GetPrimAtPath(root_path)

        sr = bbox_cache.ComputeWorldBound(root).ComputeAlignedRange()
        g0 = self.w2g(sr.GetMin()[0], sr.GetMin()[1])
        g1 = self.w2g(sr.GetMax()[0], sr.GetMax()[1])
        self.grid[g0[1]:g1[1]+1, g0[0]:g1[0]+1] = self.FREE

        z_lo = self.floor_z + 0.05
        z_hi = self.floor_z + self.robot_height
        inflate = int(math.ceil(self.inflate_radius / self.res))
        LARGE_XY = 3.0

        raw_obs = np.zeros((self.H, self.W), np.uint8)
        n_aabb = n_vert = 0
        mesh_log = []

        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if (UsdGeom.Imageable(prim).ComputeVisibility()
                    == UsdGeom.Tokens.invisible):
                continue
            try:
                r = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            except Exception:
                continue
            mn, mx = r.GetMin(), r.GetMax()
            if mx[2] < z_lo or mn[2] > z_hi:
                continue

            xy_diag = math.hypot(mx[0] - mn[0], mx[1] - mn[1])

            # ── Extract vertices & z-filter (shared for all meshes) ──
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            if not points or len(points) == 0:
                continue

            xf = xf_cache.GetLocalToWorldTransform(prim)
            xf_np = np.array(
                [[xf[i][j] for j in range(4)] for i in range(4)],
                dtype=np.float64)

            pts = np.empty((len(points), 3), dtype=np.float64)
            for i, p in enumerate(points):
                pts[i] = (p[0], p[1], p[2])
            pts_h = np.hstack([pts, np.ones((len(pts), 1))])
            world = (pts_h @ xf_np)[:, :3]

            z_ok = (world[:, 2] >= z_lo) & (world[:, 2] <= z_hi)
            if not z_ok.any():
                continue

            if xy_diag < LARGE_XY:
                # Small mesh: z-filtered AABB
                vx = world[z_ok, 0]
                vy = world[z_ok, 1]
                gx0, gy0 = self.w2g(vx.min(), vy.min())
                gx1, gy1 = self.w2g(vx.max(), vy.max())
                raw_obs[gy0:gy1 + 1, gx0:gx1 + 1] = 1
                n_aabb += 1
                mesh_log.append(f"  AABB  {prim.GetName():50s} "
                                f"xy={xy_diag:.1f}m")
            else:
                # Large mesh: vertex + edge rasterisation
                gx_all = ((world[:, 0] - self.xmin) / self.res).astype(np.int32)
                gy_all = ((world[:, 1] - self.ymin) / self.res).astype(np.int32)

                v_ok = (z_ok
                        & (gx_all >= 0) & (gx_all < self.W)
                        & (gy_all >= 0) & (gy_all < self.H))
                raw_obs[gy_all[v_ok], gx_all[v_ok]] = 1

                fvc_raw = mesh.GetFaceVertexCountsAttr().Get()
                fvi_raw = mesh.GetFaceVertexIndicesAttr().Get()
                if fvc_raw and fvi_raw:
                    fvc_np = np.asarray(fvc_raw, dtype=np.int32)
                    fvi_np = np.asarray(fvi_raw, dtype=np.int64)
                    offsets = np.empty(len(fvc_np) + 1, dtype=np.int64)
                    offsets[0] = 0
                    np.cumsum(fvc_np, out=offsets[1:])
                    edge_a = fvi_np.copy()
                    edge_b = np.roll(fvi_np, -1)
                    edge_b[offsets[1:] - 1] = fvi_np[offsets[:-1]]
                    both_z = z_ok[edge_a] & z_ok[edge_b]
                    ea = edge_a[both_z]
                    eb = edge_b[both_z]
                    if len(ea) > 0:
                        # Filter out long edges that may span door openings
                        dx = world[ea, 0] - world[eb, 0]
                        dy = world[ea, 1] - world[eb, 1]
                        MAX_EDGE_M = 0.5
                        short = (dx * dx + dy * dy) <= MAX_EDGE_M * MAX_EDGE_M
                        ea = ea[short]
                        eb = eb[short]
                    if len(ea) > 0:
                        gx_c = np.clip(gx_all, 0, self.W - 1)
                        gy_c = np.clip(gy_all, 0, self.H - 1)
                        pa = np.column_stack([gx_c[ea], gy_c[ea]]).tolist()
                        pb = np.column_stack([gx_c[eb], gy_c[eb]]).tolist()
                        for a_pt, b_pt in zip(pa, pb):
                            cv2.line(raw_obs, a_pt, b_pt, 1, 1)

                mesh_log.append(f"  VERT  {prim.GetName():50s} "
                                f"xy={xy_diag:.1f}m  verts={len(points)}")
                n_vert += 1

        self.raw_obs = raw_obs.copy()

        if inflate > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * inflate + 1, 2 * inflate + 1))
            raw_obs = cv2.dilate(raw_obs, kernel)

        self.grid[(raw_obs > 0) & (self.grid == self.FREE)] = self.OBSTACLE

        free = int((self.grid == self.FREE).sum())
        obs = int((self.grid == self.OBSTACLE).sum())
        print(f"[BEV] {n_aabb} small(AABB) + {n_vert} large(vertex) meshes  "
              f"free={free}  obs={obs}")
        print("[BEV] Obstacle mesh list:")
        for line in mesh_log:
            print(line)

    def is_free(self, x, y):
        gx, gy = self.w2g(x, y)
        return self.grid[gy, gx] == self.FREE

    def sample_free(self, rng):
        ys, xs = np.where(self.grid == self.FREE)
        if len(ys) == 0:
            raise RuntimeError("No free cells in grid")
        i = rng.integers(len(ys))
        return self.g2w(xs[i], ys[i])

    def sample_free_safe(self, rng, min_wall_dist=0.6):
        """Sample a free cell at least *min_wall_dist* from any obstacle."""
        if not hasattr(self, "_safe_cache") or self._safe_dist != min_wall_dist:
            buf = int(math.ceil(min_wall_dist / self.res))
            if buf > 0:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * buf + 1, 2 * buf + 1))
                free_u8 = (self.grid == self.FREE).astype(np.uint8)
                eroded = cv2.erode(free_u8, kernel)
                self._safe_ys, self._safe_xs = np.where(eroded > 0)
            else:
                self._safe_ys, self._safe_xs = np.where(
                    self.grid == self.FREE)
            self._safe_dist = min_wall_dist
            self._safe_cache = True
            print(f"[BEV] Safe zone (>{min_wall_dist}m from wall): "
                  f"{len(self._safe_ys)} cells")
        if len(self._safe_ys) == 0:
            return self.sample_free(rng)
        i = rng.integers(len(self._safe_ys))
        return self.g2w(self._safe_xs[i], self._safe_ys[i])

    # ── A* path planning on the grid ─────────────────────────────────
    def astar(self, sx, sy, gx, gy):
        """A* on the BEV grid. Returns list of (world_x, world_y) or None."""
        s = self.w2g(sx, sy)
        g = self.w2g(gx, gy)
        if self.grid[s[1], s[0]] != self.FREE:
            return None
        if self.grid[g[1], g[0]] != self.FREE:
            return None

        H, W = self.H, self.W
        INF = float("inf")
        g_score = np.full((H, W), INF, np.float32)
        g_score[s[1], s[0]] = 0
        came_from = np.full((H, W, 2), -1, np.int32)

        import heapq
        def heur(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        open_set = [(heur(s, g), 0.0, s[0], s[1])]
        closed = np.zeros((H, W), np.bool_)
        DIRS = [(-1,0),(1,0),(0,-1),(0,1),
                (-1,-1),(-1,1),(1,-1),(1,1)]
        COSTS = [1,1,1,1, 1.414,1.414,1.414,1.414]

        while open_set:
            _, gc, cx, cy = heapq.heappop(open_set)
            if closed[cy, cx]:
                continue
            closed[cy, cx] = True
            if (cx, cy) == g:
                path = []
                px, py = g
                while (px, py) != (-1, -1):
                    path.append(self.g2w(px, py))
                    npx, npy = came_from[py, px]
                    px, py = int(npx), int(npy)
                path.reverse()
                return path
            for (dx, dy), cost in zip(DIRS, COSTS):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < W and 0 <= ny < H and not closed[ny, nx]:
                    if self.grid[ny, nx] == self.FREE:
                        ng = gc + cost
                        if ng < g_score[ny, nx]:
                            g_score[ny, nx] = ng
                            came_from[ny, nx] = [cx, cy]
                            f = ng + heur((nx, ny), g)
                            heapq.heappush(open_set, (f, ng, nx, ny))
        return None

    # ── 2-D horizontal raycasting (helper for cast_rays_3d) ──────────
    def _cast_horizontal(self, x, y, angles, max_range=20.0):
        """Cast 2D rays at given world-frame angles. Returns distances (N,)."""
        n_rays = len(angles)
        n_samples = int(max_range / (self.res * 0.5)) + 1
        t = np.linspace(0, max_range, n_samples).astype(np.float32)

        dx = np.cos(angles)
        dy = np.sin(angles)
        px = x + np.outer(dx, t)
        py = y + np.outer(dy, t)

        gx = ((px - self.xmin) / self.res).astype(np.int32)
        gy = ((py - self.ymin) / self.res).astype(np.int32)

        in_bounds = (gx >= 0) & (gx < self.W) & (gy >= 0) & (gy < self.H)
        gx_s = np.clip(gx, 0, self.W - 1)
        gy_s = np.clip(gy, 0, self.H - 1)
        cells = self.grid[gy_s, gx_s]

        hit = (cells == self.OBSTACLE) | (~in_bounds)
        first_idx = np.argmax(hit, axis=1)
        has_hit = hit[np.arange(n_rays), first_idx]
        depths = np.where(has_hit, t[first_idx], max_range)
        return depths.astype(np.float32)

    # ── 3-D perspective raycasting (matching training's pinhole cam) ──
    def cast_rays_3d(self, x, y, theta,
                     render_w=64, render_h=48,
                     h_fov=None, v_fov=None,
                     camera_height=0.5, obstacle_height=2.0,
                     max_range=20.0):
        """Cast 3D perspective rays matching training's pinhole camera model.

        Camera coord: x=forward, y=right, z=up.  Each pixel (row, col)
        has ray direction [1, u[col], v[row]] normalised — exactly like
        sim_env.py.  Returns depth image of shape (render_h, render_w).
        """
        if h_fov is None:
            h_fov = 2 * math.atan(1.8)
        if v_fov is None:
            v_fov = 2 * math.atan(1.35)

        half_h_tan = math.tan(h_fov / 2)
        half_v_tan = math.tan(v_fov / 2)

        u = np.linspace(half_h_tan, -half_h_tan, render_w)   # (W,) left→right
        v = np.linspace(half_v_tan, -half_v_tan, render_h)   # (H,) top→bottom

        h_angles = theta + np.arctan(u)
        h_dists = self._cast_horizontal(x, y, h_angles, max_range)  # (W,)

        vv, uu = np.meshgrid(v, u, indexing='ij')    # both (H, W)
        d_norm = np.sqrt(1.0 + uu ** 2 + vv ** 2)    # ray length factor
        sqrt_1u2 = np.sqrt(1.0 + uu ** 2)            # horizontal factor

        h_d = h_dists[np.newaxis, :]                  # (1, W)

        depth = np.full((render_h, render_w), max_range, np.float32)

        # --- Obstacle side hit ---
        # At horizontal distance h_d, the ray z is:
        #   z_at_obs = camera_height + h_d * v / sqrt(1 + u²)
        # 3D distance = h_d * d_norm / sqrt(1 + u²)
        z_at_obs = camera_height + h_d * vv / sqrt_1u2
        obs_valid = (z_at_obs >= 0) & (z_at_obs <= obstacle_height)
        obs_3d = h_d * d_norm / sqrt_1u2
        depth = np.where(obs_valid, np.minimum(depth, obs_3d), depth)

        # --- Ground hit (z = 0) ---
        # camera_height + t * (v / d_norm) = 0  =>  t = -camera_height * d_norm / v
        with np.errstate(divide='ignore', invalid='ignore'):
            t_ground = np.where(
                vv < -1e-6,
                -camera_height * d_norm / vv,
                max_range + 1.0
            )
        ground_valid = (vv < -1e-6) & (t_ground > 0)
        depth = np.where(ground_valid, np.minimum(depth, t_ground), depth)

        # --- Obstacle ceiling hit (z = obstacle_height) ---
        # For upward rays that overshoot the obstacle side, they may
        # still hit the obstacle's top surface.
        # t_ceil = (obstacle_height - camera_height) * d_norm / v
        # Valid when: looking up, and horizontal dist at ceil < h_d
        dz_above = obstacle_height - camera_height
        if dz_above > 0:
            with np.errstate(divide='ignore', invalid='ignore'):
                t_ceil = np.where(
                    vv > 1e-6,
                    dz_above * d_norm / vv,
                    max_range + 1.0
                )
            h_dist_at_ceil = t_ceil * sqrt_1u2 / d_norm
            ceil_valid = (vv > 1e-6) & (t_ceil > 0) & (h_dist_at_ceil >= h_d)
            depth = np.where(ceil_valid, np.minimum(depth, t_ceil), depth)

        return np.clip(depth, 0.0, max_range).astype(np.float32)

    # ── Legacy 2-D raycasting (kept for reference) ────────────────────
    def cast_rays(self, x, y, theta, n_rays=16,
                  fov=2*math.atan(1.8), max_range=20.0):
        """Cast horizontal rays, return distances (n_rays,)."""
        angles = theta + np.linspace(fov / 2, -fov / 2, n_rays)
        return self._cast_horizontal(x, y, angles, max_range)

    # ── Visualisation ────────────────────────────────────────────────
    def render_image(self, traj=None, goal=None, path=None):
        img = np.zeros((self.H, self.W, 3), np.uint8)
        img[self.grid == self.UNKNOWN]  = (80, 80, 80)
        img[self.grid == self.FREE]     = (255, 255, 255)
        inflate_only = (self.grid == self.OBSTACLE) & (self.raw_obs == 0)
        actual_obs   = (self.grid == self.OBSTACLE) & (self.raw_obs > 0)
        img[inflate_only] = (180, 200, 230)   # light pink — inflation zone
        img[actual_obs]   = (50, 50, 180)     # dark red  — real obstacle

        if path is not None and len(path) > 1:
            for i in range(len(path) - 1):
                p0 = self.w2g(path[i][0], path[i][1])
                p1 = self.w2g(path[i+1][0], path[i+1][1])
                cv2.line(img, p0, p1, (0, 200, 200), 1, cv2.LINE_AA)

        if traj is not None and len(traj) > 1:
            for i in range(len(traj) - 1):
                p0 = self.w2g(traj[i][0], traj[i][1])
                p1 = self.w2g(traj[i+1][0], traj[i+1][1])
                cv2.line(img, p0, p1, (255, 180, 0), 1, cv2.LINE_AA)
            s = self.w2g(traj[0][0], traj[0][1])
            cv2.circle(img, s, 4, (0, 200, 0), -1)
            e = self.w2g(traj[-1][0], traj[-1][1])
            cv2.circle(img, e, 4, (0, 0, 255), -1)
        if goal is not None:
            g = self.w2g(goal[0], goal[1])
            cv2.drawMarker(img, g, (0, 255, 255), cv2.MARKER_STAR, 10, 2)
        return np.flipud(img)


# ══════════════════════════════════════════════════════════════════════
#  3. Depth processing & observation building  (aligned with training)
# ══════════════════════════════════════════════════════════════════════

def depth_to_policy_input(raw_depth, max_range=20.0):
    """Convert raw 3D-raycasted depth (H_render, W_render) to inverse-depth
    (12, 16) matching training: inv = 3/clip(d, 0.3, 24) - 0.6, then 4× max-pool."""
    d = np.clip(raw_depth, 0.3, 24.0)
    inv = (3.0 / d - 0.6).astype(np.float32)
    t = torch.from_numpy(inv).float().unsqueeze(0).unsqueeze(0)
    return F.adaptive_max_pool2d(t, (12, 16)).squeeze().numpy()


def build_obs(rx, ry, rt, gx, gy, margin=0.2):
    dx, dy = gx - rx, gy - ry
    c, s = math.cos(rt), math.sin(rt)
    return np.array([c*dx + s*dy, -s*dx + c*dy,
                     math.sqrt(dx*dx + dy*dy + 1e-8), margin],
                    dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════
#  4. Path utilities
# ══════════════════════════════════════════════════════════════════════

def compute_path_length(path):
    d = 0.0
    for i in range(len(path) - 1):
        d += math.hypot(path[i+1][0] - path[i][0],
                        path[i+1][1] - path[i][1])
    return d


def plan_waypoint_path(bev, rng, n_waypoints, min_wall_dist):
    """Sample *n_waypoints* random safe positions, sort by angle to form a
    loop, then chain A* segments into one long path."""
    pts = []
    for _ in range(n_waypoints * 10):
        if len(pts) >= n_waypoints:
            break
        p = bev.sample_free_safe(rng, min_wall_dist)
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 1.5
               for q in pts):
            pts.append(p)
    if len(pts) < 2:
        return None, pts

    arr = np.array(pts)
    cx, cy = arr[:, 0].mean(), arr[:, 1].mean()
    angles = np.arctan2(arr[:, 1] - cy, arr[:, 0] - cx)
    order = np.argsort(angles)
    pts = [pts[i] for i in order]

    full_path = []
    for i in range(len(pts)):
        a = pts[i]
        b = pts[(i + 1) % len(pts)]
        seg = bev.astar(a[0], a[1], b[0], b[1])
        if seg is None:
            return None, pts
        if full_path:
            seg = seg[1:]
        full_path.extend(seg)
    return full_path, pts


def simplify_path(path, epsilon=0.3):
    """Ramer-Douglas-Peucker simplification."""
    if len(path) <= 2:
        return path
    pts = np.array(path)
    d_line = np.abs(np.cross(pts[-1] - pts[0], pts[0] - pts)) / (
        np.linalg.norm(pts[-1] - pts[0]) + 1e-9)
    idx = np.argmax(d_line)
    if d_line[idx] > epsilon:
        left = simplify_path(path[:idx+1], epsilon)
        right = simplify_path(path[idx:], epsilon)
        return left[:-1] + right
    return [path[0], path[-1]]


def interpolate_along_path(path, dist):
    """Return (x, y) at `dist` metres along path."""
    acc = 0.0
    for i in range(len(path) - 1):
        seg = math.hypot(path[i+1][0] - path[i][0],
                         path[i+1][1] - path[i][1])
        if acc + seg >= dist:
            t = (dist - acc) / max(seg, 1e-9)
            x = path[i][0] + t * (path[i+1][0] - path[i][0])
            y = path[i][1] + t * (path[i+1][1] - path[i][1])
            return (x, y)
        acc += seg
    return (path[-1][0], path[-1][1])


# ══════════════════════════════════════════════════════════════════════
#  5. Policy wrapper
# ══════════════════════════════════════════════════════════════════════

class PolicyWrapper:
    def __init__(self, ckpt_path, max_v=1.0, max_w=1.5):
        self.device = torch.device("cpu")
        self.model = PolicyNetwork(
            dim_obs=4, hidden_dim=192,
            max_v=max_v, max_w=max_w,
        )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["policy"])
        self.model.eval()
        self.hx = None
        print(f"[Policy] Loaded {ckpt_path}  (iter {ckpt.get('iter', '?')})")

    def reset(self):
        self.hx = None

    @torch.no_grad()
    def step(self, depth_12x16: np.ndarray, obs: np.ndarray):
        d = torch.from_numpy(depth_12x16).float().unsqueeze(0).unsqueeze(0)
        o = torch.from_numpy(obs).float().unsqueeze(0)
        v, w, self.hx = self.model(d, o, self.hx)
        return float(v), float(w)


# ══════════════════════════════════════════════════════════════════════
#  6. Recording
# ══════════════════════════════════════════════════════════════════════

class Recorder:
    def __init__(self, out_dir, ep_id, fps=10):
        self.prefix = os.path.join(out_dir, f"ep_{ep_id:03d}")
        self.fps = fps
        self.traj = []
        self.vel_log = []
        self.inv_depth_log = []
        os.makedirs(out_dir, exist_ok=True)

    def add(self, x, y, theta, v=0, w=0, inv_depth=None):
        self.traj.append((x, y, theta))
        self.vel_log.append((v, w))
        if inv_depth is not None:
            self.inv_depth_log.append(inv_depth.copy())

    # ── Figure 1: BEV ────────────────────────────────────────────────
    def save_bev(self, bev: BEVGrid, goal, planned_path=None,
                 status="", final_dist=0.0):
        """BEV with occupancy grid, A* planned path, robot trajectory, legends."""
        traj = np.array(self.traj)
        T = len(traj)
        if T < 2:
            return

        fig, ax = plt.subplots(figsize=(9, 9))

        grid_rgb = np.ones((bev.H, bev.W, 3), dtype=np.float32)
        grid_rgb[bev.grid == bev.UNKNOWN]  = [0.50, 0.50, 0.50]
        grid_rgb[bev.grid == bev.FREE]     = [0.95, 0.95, 0.95]
        grid_rgb[bev.grid == bev.OBSTACLE] = [0.28, 0.28, 0.33]
        ax.imshow(grid_rgb, origin='lower',
                  extent=[bev.xmin, bev.xmax, bev.ymin, bev.ymax],
                  aspect='equal', zorder=0)

        if planned_path is not None and len(planned_path) > 1:
            pp = np.array(planned_path)
            ax.plot(pp[:, 0], pp[:, 1], '--', color='#e74c3c',
                    linewidth=2.2, alpha=0.85, label='A* planned path',
                    zorder=3)
            ax.plot(pp[::max(1, len(pp) // 15), 0],
                    pp[::max(1, len(pp) // 15), 1],
                    'o', color='#e74c3c', markersize=3, alpha=0.6, zorder=3)

        colors = plt.cm.viridis(np.linspace(0, 1, T))
        for i in range(T - 1):
            ax.plot(traj[i:i + 2, 0], traj[i:i + 2, 1],
                    color=colors[i], linewidth=1.8, zorder=4)
        ax.plot([], [], '-', color=plt.cm.viridis(0.5), linewidth=2.0,
                label='Robot trajectory')

        arrow_step = max(1, T // 12)
        for i in range(0, T, arrow_step):
            dx = np.cos(traj[i, 2]) * 0.35
            dy = np.sin(traj[i, 2]) * 0.35
            ax.annotate("", xy=(traj[i, 0] + dx, traj[i, 1] + dy),
                        xytext=(traj[i, 0], traj[i, 1]),
                        arrowprops=dict(arrowstyle="->",
                                        color=colors[i], lw=1.5),
                        zorder=5)

        ax.plot(traj[0, 0], traj[0, 1], 'o', color='#2ecc71',
                markersize=12, markeredgecolor='k', markeredgewidth=0.8,
                zorder=10, label='Start')
        ax.plot(goal[0], goal[1], '*', color='#e67e22',
                markersize=18, markeredgecolor='k', markeredgewidth=0.5,
                zorder=10, label='Goal')
        ax.add_patch(plt.Circle((traj[-1, 0], traj[-1, 1]), 0.3,
                                fc='#3498db', alpha=0.35, ec='#2980b9',
                                ls='--', lw=1.0, zorder=6,
                                label='Final pos'))

        ax.set_xlabel("X (m)", fontsize=10)
        ax.set_ylabel("Y (m)", fontsize=10)
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.15)

        vs = [vl[0] for vl in self.vel_log]
        ws = [vl[1] for vl in self.vel_log]
        avg_v = np.mean(vs) if vs else 0
        avg_w = np.mean(np.abs(ws)) if ws else 0
        ax.set_title(f"{status}  |  d_final = {final_dist:.2f} m  |  "
                     f"{T - 1} steps  |  avg_v={avg_v:.2f}  avg|ω|={avg_w:.2f}",
                     fontsize=11, fontweight='bold')

        fig.tight_layout()
        fig.savefig(f"{self.prefix}_bev.png", dpi=120)
        plt.close(fig)
        np.save(f"{self.prefix}_traj.npy", traj)
        print(f"  BEV  → {self.prefix}_bev.png")

    # ── Figure 2: Inverse depth strip ────────────────────────────────
    def save_depth(self, status="", final_dist=0.0, n_snap=8):
        """Time-series of v/ω + inverse-depth snapshots, with colorbar legend."""
        traj = np.array(self.traj)
        T = len(traj)
        if T < 2 or not self.inv_depth_log:
            return

        vs = np.array([vl[0] for vl in self.vel_log])
        ws = np.array([vl[1] for vl in self.vel_log])
        n_snap = min(n_snap, len(self.inv_depth_log))
        snap_idx = np.linspace(0, len(self.inv_depth_log) - 1,
                               n_snap, dtype=int)

        fig = plt.figure(figsize=(2.8 * n_snap, 5.5))
        gs = gridspec.GridSpec(2, n_snap, height_ratios=[0.35, 1],
                               hspace=0.35, wspace=0.30)

        # ── Top: v / ω time series (spans all columns) ──
        ax_ts = fig.add_subplot(gs[0, :])
        t_arr = np.arange(len(vs))
        ax_ts.plot(t_arr, vs, label='v (m/s)', linewidth=1.2, color='#1f77b4')
        ax_ts.plot(t_arr[:len(ws)], ws, label='ω (rad/s)',
                   linewidth=1.2, color='#ff7f0e')
        for sidx in snap_idx:
            ax_ts.axvline(sidx, color='gray', alpha=0.25, linewidth=0.8,
                          linestyle=':')
        ax_ts.legend(fontsize=8, loc='upper right', framealpha=0.9)
        ax_ts.set_xlim(0, max(T - 1, 1))
        ax_ts.set_ylabel("v / ω", fontsize=9)
        avg_v = vs.mean() if len(vs) else 0
        avg_w = np.abs(ws).mean() if len(ws) else 0
        ax_ts.set_title(f"{status}  d={final_dist:.2f}m  |  "
                        f"avg_v={avg_v:.2f}  avg|ω|={avg_w:.2f}",
                        fontsize=10, fontweight='bold')

        # ── Bottom: inverse-depth image snapshots ──
        depth_axes = []
        im = None
        for si, sidx in enumerate(snap_idx):
            ax_d = fig.add_subplot(gs[1, si])
            depth_axes.append(ax_d)
            if sidx >= len(self.inv_depth_log):
                ax_d.set_visible(False)
                continue
            d = self.inv_depth_log[sidx]
            im = ax_d.imshow(d, cmap='magma', aspect='auto', origin='upper',
                             vmin=-0.6, vmax=5.0)
            v_val = vs[sidx] if sidx < len(vs) else 0
            w_val = ws[sidx] if sidx < len(ws) else 0
            ax_d.set_title(f"t={sidx}  v={v_val:.2f} ω={w_val:+.2f}",
                           fontsize=7)
            ax_d.set_xticks([])
            ax_d.set_yticks([])
            ax_d.set_xlabel(f"step {sidx}", fontsize=6)

        if im is not None:
            cbar = fig.colorbar(im, ax=depth_axes, fraction=0.018, pad=0.03)
            cbar.set_label('Inverse depth  (3 / d − 0.6)', fontsize=8)
            cbar.ax.tick_params(labelsize=7)

        fig.savefig(f"{self.prefix}_depth.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Depth → {self.prefix}_depth.png")


# ══════════════════════════════════════════════════════════════════════
#  7. Episode runner (3D perspective depth, moving waypoint)
# ══════════════════════════════════════════════════════════════════════

def run_episode(bev, policy, planned_path, args, rec):
    policy.reset()
    sx, sy = planned_path[0]
    heading = math.atan2(planned_path[1][1] - planned_path[0][1],
                         planned_path[1][0] - planned_path[0][0])
    x, y, theta = sx, sy, heading
    collision = reached = False
    steps = 0
    v_accum, w_accum = [], []

    path_total_len = compute_path_length(planned_path)
    final_gx, final_gy = planned_path[-1]
    wp_along = min(args.segment_length, path_total_len)
    h_fov = args.fov if args.fov is not None else 2 * math.atan(1.8)
    v_fov = args.v_fov if args.v_fov is not None else 2 * math.atan(1.35)

    for step in range(args.max_steps):
        # 3D perspective depth matching training's pinhole camera
        raw_depth = bev.cast_rays_3d(
            x, y, theta,
            render_w=args.render_w, render_h=args.render_h,
            h_fov=h_fov, v_fov=v_fov,
            camera_height=args.camera_height,
            obstacle_height=args.obstacle_height,
            max_range=args.max_depth)

        d16 = depth_to_policy_input(raw_depth, max_range=args.max_depth)

        # Moving waypoint: advance along path
        min_lead = args.segment_length * 0.5
        while wp_along < path_total_len:
            wp = interpolate_along_path(planned_path, wp_along)
            if math.hypot(x - wp[0], y - wp[1]) >= min_lead:
                break
            wp_along = min(wp_along + 0.5, path_total_len)
        wp = interpolate_along_path(planned_path, wp_along)
        progress_along_path = max(0.0, wp_along - args.segment_length)

        obs = build_obs(x, y, theta, wp[0], wp[1])
        v, w = policy.step(d16, obs)

        v_accum.append(v)
        w_accum.append(w)

        if step < 5 or (step + 1) % 100 == 0:
            d_min, d_max, d_mean = d16.min(), d16.max(), d16.mean()
            d2final = math.hypot(x - final_gx, y - final_gy)
            print(f"  t={step:3d}  v={v:.3f} w={w:+.3f}  "
                  f"inv_d[{d_min:.2f},{d_mean:.2f},{d_max:.2f}]  "
                  f"progress={progress_along_path:.1f}/{path_total_len:.1f}m  "
                  f"d2goal={d2final:.1f}")

        rec.add(x, y, theta, v=v, w=w, inv_depth=d16)

        # Kinematics: update position with OLD theta, then update theta
        # (matches training and eval_isaacsim_simple.py)
        x += v * math.cos(theta) * args.dt
        y += v * math.sin(theta) * args.dt
        theta += w * args.dt
        steps = step + 1

        if not bev.is_free(x, y):
            collision = True
            print(f"  step {step}: COLLISION ({x:.1f}, {y:.1f})")
            break

        d2final = math.hypot(x - final_gx, y - final_gy)
        if d2final < args.goal_tolerance:
            reached = True
            print(f"  step {step}: REACHED GOAL  d={d2final:.2f}m")
            break

    avg_v = np.mean(v_accum) if v_accum else 0
    avg_w = np.mean(np.abs(w_accum)) if w_accum else 0
    total_dist = sum(abs(vi) * args.dt for vi in v_accum)
    fd = math.hypot(x - final_gx, y - final_gy)
    print(f"  velocity stats: avg_v={avg_v:.4f} avg|w|={avg_w:.3f} "
          f"total_travel={total_dist:.2f}m  "
          f"progress={progress_along_path:.1f}/{path_total_len:.1f}m")

    return {"reached": reached, "collision": collision,
            "steps": steps, "final_dist": fd,
            "path_length": path_total_len,
            "progress": progress_along_path}


# ══════════════════════════════════════════════════════════════════════
#  8. Main
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Diff-Phys VLN  ──  IsaacSim Closed-Loop Evaluation")
    print("=" * 60)

    # ── 1. Load scene ──
    stage, root_path = load_scene(args.scene,
                                  keep_rooms_str=args.keep_rooms)
    bounds = compute_bounds(stage, root_path)

    # ── 2. Hide floor / ceiling / door / window prims by keyword ──
    keywords = [k.strip().lower()
                for k in args.hide_keywords.split(",") if k.strip()]
    hidden_prims = hide_prims_by_keywords(stage, root_path, keywords)

    # ── 3. Build BEV grid ──
    bev = BEVGrid(bounds, args.grid_resolution,
                  args.robot_height, args.planning_radius)
    bev.build(stage, root_path)

    os.makedirs(args.output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(args.output_dir, "bev_grid.png"),
                bev.render_image())
    print(f"[BEV] Saved grid → {args.output_dir}/bev_grid.png")

    # ── 4. Auto-compute obstacle_height from scene bounds ──
    if args.obstacle_height is None:
        args.obstacle_height = bounds["max"][2] - bounds["floor_z"]
        print(f"[Auto] obstacle_height = {args.obstacle_height:.2f} m")
    h_fov = args.fov if args.fov is not None else 2 * math.atan(1.8)
    v_fov = args.v_fov if args.v_fov is not None else 2 * math.atan(1.35)
    print(f"[Camera] h_fov={math.degrees(h_fov):.1f}°  "
          f"v_fov={math.degrees(v_fov):.1f}°  "
          f"cam_h={args.camera_height}m  "
          f"render={args.render_w}x{args.render_h}")

    # ── 5. Load policy ──
    policy = PolicyWrapper(args.checkpoint,
                           max_v=args.max_v, max_w=args.max_w)

    # ── 6. Run episodes ──
    rng = np.random.default_rng(args.seed)
    results = []
    for ep in range(args.num_episodes):
        print(f"\n{'─' * 50}")
        print(f"Episode {ep}/{args.num_episodes}")

        # Multi-waypoint path: sample N safe points, sort by angle, chain A*
        for attempt in range(50):
            raw_path, wp_pts = plan_waypoint_path(
                bev, rng, args.num_waypoints, args.min_wall_dist)
            if raw_path is not None:
                path_len = compute_path_length(raw_path)
                if path_len >= args.min_path_length:
                    break
        else:
            print(f"  [SKIP] Could not plan a valid multi-waypoint path")
            continue

        planned_path = simplify_path(raw_path, epsilon=0.3)
        path_len = compute_path_length(planned_path)
        sx, sy = planned_path[0]
        gx, gy = planned_path[-1]
        print(f"  {len(wp_pts)} waypoints → A* path={path_len:.1f}m  "
              f"({len(raw_path)} → {len(planned_path)} nodes)  "
              f"start=({sx:.1f},{sy:.1f})  goal=({gx:.1f},{gy:.1f})")

        rec = Recorder(args.output_dir, ep)
        result = run_episode(bev, policy, planned_path, args, rec)

        status = ("REACHED" if result["reached"]
                  else "COLLISION" if result["collision"]
                  else "TIMEOUT")
        rec.save_bev(bev, (gx, gy), planned_path=planned_path,
                     status=status, final_dist=result["final_dist"])
        rec.save_depth(status=status, final_dist=result["final_dist"])

        result["episode"] = ep
        result["status"] = status
        results.append(result)
        print(f"  ⇒ {status}  final_dist={result['final_dist']:.2f}m  "
              f"steps={result['steps']}")

    # ── 7. Summary ──
    print(f"\n{'=' * 60}")
    print(f"  Results: {len(results)} episodes")
    print(f"{'=' * 60}")
    if results:
        n_reached = sum(1 for r in results if r["reached"])
        n_collision = sum(1 for r in results if r["collision"])
        n_timeout = len(results) - n_reached - n_collision
        avg_dist = np.mean([r["final_dist"] for r in results])
        avg_progress = np.mean([r["progress"] for r in results])
        print(f"  Reached: {n_reached}/{len(results)}  "
              f"Collision: {n_collision}  Timeout: {n_timeout}")
        print(f"  Avg final dist: {avg_dist:.2f}m  "
              f"Avg progress: {avg_progress:.1f}m")

    # ── 8. Clean up ──
    restore_prims(hidden_prims)
    sim_app.close()


if __name__ == "__main__":
    main()
