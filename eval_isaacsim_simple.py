#!/usr/bin/env python3
"""
Closed-loop evaluation in IsaacSim using a PROCEDURAL 3-D arena that
mirrors the training environment's obstacle distribution.

Training uses 2-D raycasting; here we create actual 3-D obstacles
(cylinders, boxes, capsules, triangular prisms) and use IsaacSim's
depth camera.  This tests sim-to-sim generalisation.

Usage (IsaacSim conda env):
    python eval_isaacsim_simple.py --headless
    python eval_isaacsim_simple.py --headless --num-episodes 20
"""

import argparse, math, os, sys, json
from pathlib import Path

def parse_args():
    p = argparse.ArgumentParser("IsaacSim Simple-Arena Eval")
    p.add_argument("--checkpoint",
                   default="checkpoints_diffphys/policy_005000.pth")
    p.add_argument("--output-dir", default="eval_isaac_simple_output")
    p.add_argument("--num-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=600,
                   help="Max steps per episode (enough for long paths)")
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--arena-size", type=float, default=10.0)
    p.add_argument("--robot-width", type=float, default=0.5,
                   help="Robot body width (perpendicular to heading)")
    p.add_argument("--robot-length", type=float, default=0.7,
                   help="Robot body length (along heading)")
    p.add_argument("--robot-height", type=float, default=1.2)
    p.add_argument("--max-v", type=float, default=1.0)
    p.add_argument("--max-w", type=float, default=1.5)
    p.add_argument("--goal-tolerance", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--n-circles", type=int, default=25)
    p.add_argument("--n-rectangles", type=int, default=10)
    p.add_argument("--n-capsules", type=int, default=8)
    p.add_argument("--n-triangles", type=int, default=7)
    p.add_argument("--cam-res", type=int, nargs=2, default=[64, 48],
                   help="Depth/RGB camera resolution W H (matches training 64x48)")
    p.add_argument("--segment-length", type=float, default=4.0,
                   help="Lookahead distance along path for moving waypoint")
    p.add_argument("--grid-resolution", type=float, default=0.1,
                   help="Occupancy grid cell size for A* planning")
    p.add_argument("--min-path-length", type=float, default=5.0,
                   help="Minimum path length to accept a scene")
    return p.parse_args()

args = parse_args()

from isaacsim import SimulationApp
sim_app = SimulationApp({"headless": args.headless, "width": 640, "height": 480})

import logging
import numpy as np
import torch
import torch.nn.functional as F
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from matplotlib.transforms import Affine2D

import carb.settings
import omni.kit.app
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdGeom, UsdShade, Sdf, Vt

logging.getLogger("omni.hydra").setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diff_phys_vln.model import PolicyNetwork
from path_planning import (
    build_occupancy_grid, astar, world_to_grid,
    grid_path_to_world, simplify_path_rdp,
    compute_path_length, interpolate_along_path,
)


# ══════════════════════════════════════════════════════════════════════
#  1. Build arena with 3-D obstacles
# ══════════════════════════════════════════════════════════════════════

def _set_display_color(prim, rgb):
    """Set the displayColor attribute for a Gprim."""
    gprim = UsdGeom.Gprim(prim)
    if gprim:
        gprim.CreateDisplayColorAttr().Set([Gf.Vec3f(*rgb)])


def build_arena(stage, arena_size, rng,
                n_circles, n_rectangles, n_capsules, n_triangles,
                obstacle_height=2.5):
    """Create ground, walls, and 3-D obstacles. Returns obstacle metadata."""
    a = arena_size
    h = obstacle_height

    # ── Ground plane ──
    ground = UsdGeom.Cube.Define(stage, "/Arena/Ground")
    ground.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(ground.GetPrim())
    xf.AddScaleOp().Set(Gf.Vec3f(a * 2.2, a * 2.2, 0.02))
    xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.01))
    _set_display_color(ground.GetPrim(), (0.85, 0.85, 0.82))

    # ── Walls ──
    wall_data = [
        ("East",  ( a + 0.05, 0, h/2), (0.1, a*2, h)),
        ("West",  (-a - 0.05, 0, h/2), (0.1, a*2, h)),
        ("North", (0,  a + 0.05, h/2), (a*2, 0.1, h)),
        ("South", (0, -a - 0.05, h/2), (a*2, 0.1, h)),
    ]
    for name, pos, scale in wall_data:
        w = UsdGeom.Cube.Define(stage, f"/Arena/Wall_{name}")
        w.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(w.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
        _set_display_color(w.GetPrim(), (0.45, 0.45, 0.48))

    meta = {"circles": [], "rectangles": [], "capsules": [], "triangles": []}

    # ── Circular obstacles → Cylinders ──
    for i in range(n_circles):
        cx = (rng.random() - 0.5) * a * 2
        cy = (rng.random() - 0.5) * a * 2
        r = rng.random() * 0.5 + 0.2
        cyl = UsdGeom.Cylinder.Define(stage, f"/Arena/Circle_{i}")
        cyl.GetRadiusAttr().Set(float(r))
        cyl.GetHeightAttr().Set(float(h))
        cyl.GetAxisAttr().Set("Z")
        xf = UsdGeom.Xformable(cyl.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, h / 2))
        _set_display_color(cyl.GetPrim(), (0.85, 0.33, 0.31))
        meta["circles"].append((cx, cy, r))

    # ── Rectangular obstacles → Boxes ──
    for i in range(n_rectangles):
        cx = (rng.random() - 0.5) * a * 2
        cy = (rng.random() - 0.5) * a * 2
        hw = rng.random() * 1.2 + 0.3
        hh = rng.random() * 0.45 + 0.15
        angle = rng.random() * math.pi
        box = UsdGeom.Cube.Define(stage, f"/Arena/Rect_{i}")
        box.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(box.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, h / 2))
        xf.AddRotateZOp().Set(math.degrees(angle))
        xf.AddScaleOp().Set(Gf.Vec3f(hw * 2, hh * 2, h))
        _set_display_color(box.GetPrim(), (0.90, 0.49, 0.13))
        meta["rectangles"].append((cx, cy, hw, hh, angle))

    # ── Capsule obstacles → USD Capsules ──
    for i in range(n_capsules):
        cx = (rng.random() - 0.5) * a * 2
        cy = (rng.random() - 0.5) * a * 2
        hl = rng.random() * 1.5 + 0.5
        cr = rng.random() * 0.25 + 0.15
        angle = rng.random() * math.pi
        cap = UsdGeom.Capsule.Define(stage, f"/Arena/Capsule_{i}")
        cap.GetRadiusAttr().Set(float(cr))
        cap.GetHeightAttr().Set(float(hl * 2))
        cap.GetAxisAttr().Set("Z")
        xf = UsdGeom.Xformable(cap.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, h / 2))
        xf.AddRotateZOp().Set(math.degrees(angle))
        # Tip capsule on its side so it lies in XY plane
        xf.AddRotateYOp(opSuffix="tilt").Set(90.0)
        xf.AddScaleOp().Set(Gf.Vec3f(1, 1, h / (hl * 2 + cr * 2 + 0.01)))
        _set_display_color(cap.GetPrim(), (0.61, 0.35, 0.71))
        meta["capsules"].append((cx, cy, hl, cr, angle))

    # ── Triangle obstacles → Triangular prisms (UsdGeom.Mesh) ──
    for i in range(n_triangles):
        cx = (rng.random() - 0.5) * a * 2
        cy = (rng.random() - 0.5) * a * 2
        R = rng.random() * 0.8 + 0.3
        angle = rng.random() * 2 * math.pi
        base_a = np.array([math.pi/2, math.pi/2 + 2*math.pi/3,
                           math.pi/2 + 4*math.pi/3])
        vx = R * np.cos(base_a + angle)
        vy = R * np.sin(base_a + angle)

        pts = [Gf.Vec3f(float(vx[j]), float(vy[j]), 0) for j in range(3)]
        pts += [Gf.Vec3f(float(vx[j]), float(vy[j]), float(h)) for j in range(3)]

        mesh = UsdGeom.Mesh.Define(stage, f"/Arena/Tri_{i}")
        mesh.GetPointsAttr().Set(Vt.Vec3fArray(pts))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3, 3, 4, 4, 4]))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([
            0, 2, 1,       # bottom (CW from below)
            3, 4, 5,       # top
            0, 1, 4, 3,    # side 0-1
            1, 2, 5, 4,    # side 1-2
            2, 0, 3, 5,    # side 2-0
        ]))

        xf = UsdGeom.Xformable(mesh.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(cx, cy, 0))
        _set_display_color(mesh.GetPrim(), (0.10, 0.74, 0.61))
        meta["triangles"].append((cx, cy, R, angle))

    return meta


# ══════════════════════════════════════════════════════════════════════
#  2. Robot with cameras
# ══════════════════════════════════════════════════════════════════════

class IsaacRobot:
    def __init__(self, stage, height, cam_res,
                 robot_length=0.7, robot_width=0.5):
        self.stage = stage
        self.height = height
        self.robot_length = robot_length
        self.robot_width = robot_width
        self.cam_res = tuple(cam_res)
        self.x = self.y = self.theta = 0.0
        self._build(stage)

    def _build(self, stage):
        self.root = stage.DefinePrim("/Robot", "Xform")
        xf = UsdGeom.Xformable(self.root)
        self._tr = xf.AddTranslateOp()
        self._rz = xf.AddRotateZOp()

        body = UsdGeom.Cube.Define(stage, "/Robot/Body")
        body.GetSizeAttr().Set(1.0)
        bxf = UsdGeom.Xformable(body.GetPrim())
        bxf.AddTranslateOp().Set(Gf.Vec3d(0, 0, self.height / 2))
        bxf.AddScaleOp().Set(Gf.Vec3f(
            self.robot_length, self.robot_width, self.height))
        _set_display_color(body.GetPrim(), (0.15, 0.55, 0.85))

        self._make_cam("/Robot/DepthCam", focal=10.0)
        self._make_cam("/Robot/RGBCam", focal=14.0)

        self.depth_rp = rep.create.render_product(
            "/Robot/DepthCam", self.cam_res)
        self.rgb_rp = rep.create.render_product(
            "/Robot/RGBCam", self.cam_res)
        self.depth_ann = rep.AnnotatorRegistry.get_annotator(
            "distance_to_camera")
        self.depth_ann.attach([self.depth_rp])
        self.rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb_ann.attach([self.rgb_rp])

    def _make_cam(self, path, focal):
        prim = self.stage.DefinePrim(path, "Camera")
        cam = UsdGeom.Camera(prim)
        cam.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
        prim.GetAttribute("focalLength").Set(focal)
        prim.GetAttribute("horizontalAperture").Set(36.0)
        near_clip = self.robot_length / 2 + 0.15
        prim.GetAttribute("clippingRange").Set((near_clip, 100.0))
        xf = UsdGeom.Xformable(prim)
        xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, self.height * 0.9))
        xf.AddRotateXOp(opSuffix="x").Set(90.0)
        xf.AddRotateYOp(opSuffix="y").Set(-90.0)

    def set_pose(self, x, y, theta):
        self.x, self.y, self.theta = x, y, theta
        self._tr.Set(Gf.Vec3d(x, y, 0))
        self._rz.Set(math.degrees(theta))

    def step_kinematics(self, v, w, dt):
        # Match training kinematics: use OLD theta for displacement, then update
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta += w * dt
        self.set_pose(self.x, self.y, self.theta)

    def get_depth(self):
        d = self.depth_ann.get_data()
        if d is None:
            return None
        if isinstance(d, dict):
            d = d.get("data", d)
        if d is None:
            return None
        arr = np.asarray(d, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return arr if arr.size > 0 else None

    def get_rgb(self):
        d = self.rgb_ann.get_data()
        if d is None:
            return None
        if isinstance(d, dict):
            d = d.get("data", d)
        if d is None:
            return None
        arr = np.asarray(d, dtype=np.uint8)
        return arr if arr.size > 0 else None

    def destroy(self):
        self.depth_ann.detach()
        self.rgb_ann.detach()
        self.depth_rp.destroy()
        self.rgb_rp.destroy()


# ══════════════════════════════════════════════════════════════════════
#  3. Depth processing & observation building
# ══════════════════════════════════════════════════════════════════════

def depth_to_policy_input(raw, max_range=20.0):
    """Convert raw depth (metres) to inverse-depth matching training."""
    if raw is None or raw.size == 0 or raw.ndim < 2:
        return np.full((12, 16), -0.6, dtype=np.float32)
    d = np.where(np.isfinite(raw), raw, max_range)
    d = np.clip(d, 0.3, 24.0)
    inv = (3.0 / d - 0.6).astype(np.float32)
    t = torch.from_numpy(inv).float().unsqueeze(0).unsqueeze(0)
    return F.adaptive_max_pool2d(t, (12, 16)).squeeze().numpy()


def build_obs(rx, ry, rt, gx, gy, margin=0.2):
    dx, dy = gx - rx, gy - ry
    c, s = math.cos(rt), math.sin(rt)
    return np.array([c*dx + s*dy, -s*dx + c*dy,
                     math.sqrt(dx*dx + dy*dy + 1e-8), margin],
                    dtype=np.float32)


def _build_sample_pts(half_l, half_w):
    """Return 8 sample points on the robot rectangle boundary (local frame)."""
    return [
        (-half_l, -half_w), (-half_l, 0.0), (-half_l, half_w),
        (0.0, -half_w),                      (0.0, half_w),
        (half_l, -half_w),  (half_l, 0.0),   (half_l, half_w),
    ]


def _sdf_at_point(px, py, meta, arena_size):
    """Raw signed distance from a single world-frame point to all obstacles."""
    best = float("inf")
    for cx, cy, r in meta["circles"]:
        if r <= 0:
            continue
        best = min(best, math.hypot(px - cx, py - cy) - r)
    for cx, cy, hw, hh, angle in meta["rectangles"]:
        if hw <= 0 or hh <= 0:
            continue
        dx, dy = px - cx, py - cy
        ca, sa = math.cos(angle), math.sin(angle)
        lx =  ca * dx + sa * dy
        ly = -sa * dx + ca * dy
        qx = abs(lx) - hw
        qy = abs(ly) - hh
        best = min(best,
                   math.sqrt(max(qx, 0) ** 2 + max(qy, 0) ** 2)
                   + min(max(qx, qy), 0))
    for cx, cy, hl, cr, angle in meta["capsules"]:
        if hl <= 0 or cr <= 0:
            continue
        dx, dy = px - cx, py - cy
        ca, sa = math.cos(angle), math.sin(angle)
        lx =  ca * dx + sa * dy
        ly = -sa * dx + ca * dy
        lx_c = max(-hl, min(hl, lx))
        best = min(best, math.hypot(lx - lx_c, ly) - cr)
    _TRI_BASE = [math.pi / 2,
                 math.pi / 2 + 2 * math.pi / 3,
                 math.pi / 2 + 4 * math.pi / 3]
    for cx, cy, R, angle in meta["triangles"]:
        if R <= 0:
            continue
        verts = [(cx + R * math.cos(ba + angle),
                  cy + R * math.sin(ba + angle)) for ba in _TRI_BASE]
        min_edge = float("inf")
        cross_signs = []
        for ei in range(3):
            ax_e, ay_e = verts[ei]
            bx_e, by_e = verts[(ei + 1) % 3]
            ex, ey = bx_e - ax_e, by_e - ay_e
            dx_v, dy_v = px - ax_e, py - ay_e
            e_len_sq = ex * ex + ey * ey
            t = max(0.0, min(1.0, (dx_v * ex + dy_v * ey) / max(e_len_sq, 1e-8)))
            d_edge = math.hypot(px - (ax_e + t * ex), py - (ay_e + t * ey))
            min_edge = min(min_edge, d_edge)
            cross_signs.append(ex * dy_v - ey * dx_v)
        inside = (all(c >= 0 for c in cross_signs) or
                  all(c <= 0 for c in cross_signs))
        best = min(best, -min_edge if inside else min_edge)
    a = arena_size
    best = min(best, a - px, a + px, a - py, a + py)
    return best


def is_position_clear(x, y, theta, meta, half_l, half_w, arena_size):
    """Multi-point rectangle collision check (numpy/scalar version).

    Checks 8 sample points on the robot boundary, each transformed by
    the robot's pose (x, y, theta).  Returns True iff every sample has
    positive SDF (i.e., no penetration).
    """
    ct, st = math.cos(theta), math.sin(theta)
    for lx, ly in _build_sample_pts(half_l, half_w):
        wx = x + ct * lx - st * ly
        wy = y + st * lx + ct * ly
        if _sdf_at_point(wx, wy, meta, arena_size) < 0:
            return False
    return True


def meta_to_arrays(meta):
    """Convert obstacle metadata lists to numpy arrays for path planning."""
    def _to_np(lst, ncol):
        if not lst:
            return np.zeros((0, ncol), dtype=np.float32)
        return np.array(lst, dtype=np.float32)
    return (
        _to_np(meta["circles"], 3),
        _to_np(meta["rectangles"], 5),
        _to_np(meta["capsules"], 5),
        _to_np(meta["triangles"], 4),
    )


def plan_path_for_scene(meta, sx, sy, gx, gy, arena_size,
                        robot_half_length, robot_half_width,
                        grid_resolution=0.1):
    """Build occupancy grid and run A*.  Returns simplified path or None."""
    circles, rectangles, capsules, triangles = meta_to_arrays(meta)
    grid, origin, res = build_occupancy_grid(
        circles, rectangles, capsules, triangles,
        arena_size, robot_half_length, robot_half_width, grid_resolution)
    n_cells = grid.shape[0]
    si, sj = world_to_grid(sx, sy, origin, res, n_cells)
    gi, gj = world_to_grid(gx, gy, origin, res, n_cells)
    path_cells = astar(grid, (si, sj), (gi, gj))
    if path_cells is None:
        return None
    path_world = grid_path_to_world(path_cells, origin, res)
    return simplify_path_rdp(path_world, epsilon=0.15,
                              grid=grid, origin=origin, resolution=res)


def sample_free_position(rng, meta, half_l, half_w, arena_size):
    a = arena_size
    # Phase 1: sample inside 80% of arena (random orientation)
    for _ in range(500):
        x = (rng.random() - 0.5) * a * 1.6
        y = (rng.random() - 0.5) * a * 1.6
        theta = rng.random() * 2 * math.pi
        if is_position_clear(x, y, theta, meta, half_l, half_w, arena_size):
            return x, y
    # Phase 2: expand to full arena
    for _ in range(500):
        x = (rng.random() - 0.5) * a * 1.95
        y = (rng.random() - 0.5) * a * 1.95
        theta = rng.random() * 2 * math.pi
        if is_position_clear(x, y, theta, meta, half_l, half_w, arena_size):
            return x, y
    # Phase 3: systematic grid search (worst-case theta=0)
    for gx in np.linspace(-a * 0.9, a * 0.9, 40):
        for gy in np.linspace(-a * 0.9, a * 0.9, 40):
            if is_position_clear(gx, gy, 0.0, meta, half_l, half_w, arena_size):
                return float(gx), float(gy)
    raise RuntimeError("Cannot find any free position — arena too crowded")


# ══════════════════════════════════════════════════════════════════════
#  4. Recording
# ══════════════════════════════════════════════════════════════════════

class Recorder:
    def __init__(self, out_dir, ep_id, fps=10):
        self.prefix = os.path.join(out_dir, f"ep_{ep_id:03d}")
        self.fps = fps
        self.rgb_frames = []
        self.depth_frames = []
        self.traj = []
        self.vel_log = []        # (v, w) per step
        self.inv_depth_log = []  # 12x16 inverse depth per step
        os.makedirs(out_dir, exist_ok=True)

    def add(self, rgb, depth, x, y, theta, v=None, w=None, inv_depth=None):
        if rgb is not None and rgb.size > 0:
            self.rgb_frames.append(rgb[:, :, :3].copy())
        if depth is not None and depth.size > 0:
            self.depth_frames.append(depth.copy())
        self.traj.append((x, y, theta))
        if v is not None:
            self.vel_log.append((v, w))
        if inv_depth is not None:
            self.inv_depth_log.append(inv_depth.copy())

    def save(self):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        if self.rgb_frames:
            h, w = self.rgb_frames[0].shape[:2]
            vw = cv2.VideoWriter(f"{self.prefix}_rgb.mp4", fourcc,
                                 self.fps, (w, h))
            for f in self.rgb_frames:
                vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            vw.release()

        if self.depth_frames:
            h, w = self.depth_frames[0].shape[:2]
            vw = cv2.VideoWriter(f"{self.prefix}_depth.mp4", fourcc,
                                 self.fps, (w, h))
            for f in self.depth_frames:
                norm = np.clip(f, 0, 20)
                norm = (norm / 20 * 255).astype(np.uint8)
                vw.write(cv2.applyColorMap(norm, cv2.COLORMAP_TURBO))
            vw.release()

        np.save(f"{self.prefix}_traj.npy", np.array(self.traj))
        print(f"  Saved → {self.prefix}_*")

    def save_bev(self, meta, goal, arena_size, robot_width, robot_length,
                 status, final_dist, planned_path=None):
        """Draw and save BEV trajectory plot with obstacles and planned path."""
        traj = np.array(self.traj)
        if len(traj) < 2:
            return

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_aspect("equal")
        a = arena_size
        ax.plot([-a, a, a, -a, -a], [-a, -a, a, a, -a], "k-", lw=1.5)

        # Circles
        circs = meta.get("circles", [])
        if circs:
            patches = [plt.Circle((c[0], c[1]), c[2]) for c in circs]
            ax.add_collection(PatchCollection(
                patches, facecolor="#d9534f", alpha=0.5,
                edgecolor="#a94442", linewidth=0.6))

        # Rectangles
        for r in meta.get("rectangles", []):
            cx, cy, hw, hh, angle = r
            rect = plt.Rectangle((-hw, -hh), 2 * hw, 2 * hh,
                                 facecolor="#e67e22", alpha=0.5,
                                 edgecolor="#d35400", linewidth=0.6)
            t = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
            rect.set_transform(t)
            ax.add_patch(rect)

        # Capsules
        for cap in meta.get("capsules", []):
            cx, cy, hl, cr, angle = cap
            n = 16
            th_L = np.linspace(np.pi / 2, 3 * np.pi / 2, n)
            th_R = np.linspace(-np.pi / 2, np.pi / 2, n)
            pts = np.vstack([
                np.column_stack([-hl + cr * np.cos(th_L), cr * np.sin(th_L)]),
                np.column_stack([hl + cr * np.cos(th_R), cr * np.sin(th_R)]),
            ])
            ca, sa = np.cos(angle), np.sin(angle)
            pts = pts @ np.array([[ca, sa], [-sa, ca]]) + [cx, cy]
            ax.add_patch(plt.Polygon(pts, facecolor="#9b59b6", alpha=0.5,
                                     edgecolor="#8e44ad", linewidth=0.6))

        # Triangles
        for tri in meta.get("triangles", []):
            cx, cy, R, angle = tri
            base_a = np.array([np.pi / 2, np.pi / 2 + 2 * np.pi / 3,
                               np.pi / 2 + 4 * np.pi / 3])
            verts = np.column_stack([
                cx + R * np.cos(base_a + angle),
                cy + R * np.sin(base_a + angle)])
            ax.add_patch(plt.Polygon(verts, facecolor="#1abc9c", alpha=0.5,
                                     edgecolor="#16a085", linewidth=0.6))

        # Planned A* path (dashed grey)
        if planned_path is not None and len(planned_path) > 1:
            pp = np.asarray(planned_path)
            ax.plot(pp[:, 0], pp[:, 1], "--", color="#888888",
                    linewidth=1.8, alpha=0.7, label="planned path",
                    zorder=3)
            ax.plot(pp[::max(1, len(pp) // 15), 0],
                    pp[::max(1, len(pp) // 15), 1],
                    ".", color="#888888", markersize=4, zorder=3)

        # Trajectory with time-colour gradient
        T = len(traj)
        colors = plt.cm.viridis(np.linspace(0, 1, T))
        for i in range(T - 1):
            ax.plot(traj[i:i + 2, 0], traj[i:i + 2, 1],
                    color=colors[i], linewidth=1.2)
        step = max(1, T // 10)
        for i in range(0, T, step):
            dx = np.cos(traj[i, 2]) * 0.4
            dy = np.sin(traj[i, 2]) * 0.4
            ax.annotate("", xy=(traj[i, 0] + dx, traj[i, 1] + dy),
                        xytext=(traj[i, 0], traj[i, 1]),
                        arrowprops=dict(arrowstyle="->",
                                        color=colors[i], lw=1.5))

        # Start / Goal / Final robot
        ax.plot(traj[0, 0], traj[0, 1], "o", color="#0275d8",
                markersize=8, zorder=5, label="start")
        ax.plot(goal[0], goal[1], "*", color="#5cb85c",
                markersize=14, zorder=5, label="goal")
        final_heading = traj[-1, 2]
        robot_rect = plt.Rectangle(
            (-robot_length / 2, -robot_width / 2),
            robot_length, robot_width,
            fc="#0275d8", alpha=0.3, ec="#0275d8", ls="--", lw=1.0)
        t_robot = (Affine2D().rotate(final_heading)
                   .translate(traj[-1, 0], traj[-1, 1]) + ax.transData)
        robot_rect.set_transform(t_robot)
        ax.add_patch(robot_rect)

        ax.set_xlim(-a - 1, a + 1)
        ax.set_ylim(-a - 1, a + 1)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{status}  |  d={final_dist:.2f}m  |  {T - 1} steps",
                     fontsize=11, fontweight="bold")

        fig.tight_layout()
        fig.savefig(f"{self.prefix}_bev.png", dpi=120)
        plt.close(fig)
        print(f"  BEV  → {self.prefix}_bev.png")

    def save_depth_vel(self, meta, goal, arena_size, robot_width,
                       robot_length, status, final_dist, n_snap=6):
        """BEV with velocity arrows + depth snapshot strip."""
        traj = np.array(self.traj)
        T = len(traj)
        if T < 2 or not self.vel_log or not self.inv_depth_log:
            return

        vs = np.array([vl[0] for vl in self.vel_log])
        ws = np.array([vl[1] for vl in self.vel_log])
        snap_idx = np.linspace(0, min(T - 1, len(self.inv_depth_log) - 1),
                               n_snap, dtype=int)

        import matplotlib.gridspec as gridspec
        from matplotlib.collections import LineCollection

        n_cols = n_snap
        fig = plt.figure(figsize=(3.5 * n_cols, 9))
        gs = gridspec.GridSpec(2, n_cols, height_ratios=[1.6, 1],
                               hspace=0.25, wspace=0.3)

        # ── Top: BEV ──
        ax = fig.add_subplot(gs[0, :])
        ax.set_aspect("equal")
        a = arena_size
        ax.set_xlim(-a - 1, a + 1)
        ax.set_ylim(-a - 1, a + 1)
        ax.set_facecolor("#f5f5f5")

        # obstacles
        circs = meta.get("circles", [])
        if circs:
            patches = [plt.Circle((c[0], c[1]), c[2]) for c in circs]
            from matplotlib.collections import PatchCollection as PC2
            ax.add_collection(PC2(patches, facecolor="#d9534f",
                                  alpha=0.5, edgecolor="#a94442", lw=0.6))
        for r in meta.get("rectangles", []):
            cx, cy, hw, hh, angle = r
            rect = plt.Rectangle((-hw, -hh), 2 * hw, 2 * hh,
                                 fc="#e67e22", alpha=0.5, ec="#d35400", lw=0.6)
            t = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
            rect.set_transform(t)
            ax.add_patch(rect)
        for cap in meta.get("capsules", []):
            cx, cy, hl, cr, angle = cap
            n_pts = 16
            th_L = np.linspace(np.pi / 2, 3 * np.pi / 2, n_pts)
            th_R = np.linspace(-np.pi / 2, np.pi / 2, n_pts)
            pts = np.vstack([
                np.column_stack([-hl + cr * np.cos(th_L), cr * np.sin(th_L)]),
                np.column_stack([hl + cr * np.cos(th_R), cr * np.sin(th_R)]),
            ])
            ca, sa = np.cos(angle), np.sin(angle)
            pts = pts @ np.array([[ca, sa], [-sa, ca]]) + [cx, cy]
            ax.add_patch(plt.Polygon(pts, fc="#9b59b6", alpha=0.5,
                                     ec="#8e44ad", lw=0.6))
        for tri in meta.get("triangles", []):
            cx, cy, R, angle = tri
            base_a = np.array([np.pi / 2, np.pi / 2 + 2 * np.pi / 3,
                               np.pi / 2 + 4 * np.pi / 3])
            verts = np.column_stack([
                cx + R * np.cos(base_a + angle),
                cy + R * np.sin(base_a + angle)])
            ax.add_patch(plt.Polygon(verts, fc="#1abc9c", alpha=0.5,
                                     ec="#16a085", lw=0.6))

        # trajectory colour line
        pts = traj[:, :2]
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        t_norm = np.linspace(0, 1, len(segments))
        lc = LineCollection(segments, cmap="viridis", linewidth=1.5)
        lc.set_array(t_norm)
        ax.add_collection(lc)

        # velocity arrows at snapshot steps
        dt = 0.1
        for si, sidx in enumerate(snap_idx):
            if sidx >= len(vs):
                continue
            x, y, theta = traj[sidx]
            v_val, w_val = vs[sidx], ws[sidx]
            speed = v_val * dt * 8
            dx = speed * math.cos(theta)
            dy = speed * math.sin(theta)
            color = plt.cm.viridis(t_norm[min(sidx, len(t_norm) - 1)])
            ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                        arrowprops=dict(arrowstyle="-|>", color=color,
                                        lw=2.5, mutation_scale=14))
            ax.plot(x, y, "o", color=color, ms=5, zorder=5)
            ax.text(x + 0.15, y + 0.25,
                    f"t={sidx}\nv={v_val:.2f}\nw={w_val:+.2f}",
                    fontsize=6, color=color,
                    bbox=dict(fc="white", alpha=0.7, pad=1, lw=0))

        ax.plot(traj[0, 0], traj[0, 1], "o", color="#d62728",
                ms=9, zorder=10, label="start")
        ax.plot(goal[0], goal[1], "*", color="#2ca02c",
                ms=14, zorder=10, label="goal")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.2)
        avg_v = vs.mean() if len(vs) else 0
        avg_w = np.abs(ws).mean() if len(ws) else 0
        ax.set_title(f"{status}  d={final_dist:.2f}m  |  "
                     f"avg_v={avg_v:.2f}  avg|w|={avg_w:.2f}",
                     fontsize=10, fontweight="bold")

        # ── Bottom: depth snapshots ──
        depth_axes = []
        im = None
        for si, sidx in enumerate(snap_idx):
            ax_d = fig.add_subplot(gs[1, si])
            depth_axes.append(ax_d)
            if sidx >= len(self.inv_depth_log):
                ax_d.set_visible(False)
                continue
            d = self.inv_depth_log[sidx]
            im = ax_d.imshow(d, cmap="magma", aspect="auto", origin="upper",
                             vmin=-0.6, vmax=5.0)
            v_val = vs[sidx] if sidx < len(vs) else 0
            w_val = ws[sidx] if sidx < len(ws) else 0
            ax_d.set_title(f"t={sidx}  v={v_val:.2f} w={w_val:+.2f}",
                           fontsize=8)
            ax_d.set_xticks([])
            ax_d.set_yticks([])

        if im is not None:
            fig.colorbar(im, ax=depth_axes, fraction=0.02, pad=0.02,
                         label="inv depth")

        fig.savefig(f"{self.prefix}_depth_vel.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Depth+Vel → {self.prefix}_depth_vel.png")


# ══════════════════════════════════════════════════════════════════════
#  5. Main
# ══════════════════════════════════════════════════════════════════════

def main():
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")

    print("=" * 60)
    print("  IsaacSim Simple-Arena Closed-Loop Evaluation")
    print("=" * 60)

    # Load policy (CPU — sm_120 not supported by PyTorch)
    policy = PolicyNetwork(dim_obs=4, hidden_dim=192,
                           max_v=args.max_v, max_w=args.max_w)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    policy.load_state_dict(ckpt["policy"])
    policy.eval()
    print(f"[Policy] Loaded {args.checkpoint}  "
          f"(iter {ckpt.get('iter','?')})")

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    for ep in range(args.num_episodes):
        print(f"\n{'─' * 50}")
        print(f"Episode {ep + 1}/{args.num_episodes}")

        # ── Scene generation with A* validation (retry until valid) ──
        planned_path = None
        meta = None
        sx = sy = gx = gy = 0.0
        for scene_attempt in range(50):
            omni.usd.get_context().new_stage()
            stage = omni.usd.get_context().get_stage()

            settings = carb.settings.get_settings()
            settings.set("/rtx/post/dlss/enabled", False)
            settings.set("/rtx/shadows/enabled", False)
            settings.set("/rtx/reflections/enabled", False)
            settings.set("/rtx/indirectDiffuse/enabled", False)
            settings.set("/rtx/translucency/enabled", False)
            settings.set("/rtx/ambientOcclusion/enabled", False)
            rep.orchestrator.set_capture_on_play(False)

            dl = stage.DefinePrim("/Lights/Distant", "DistantLight")
            dl.GetAttribute("inputs:intensity").Set(3000.0)
            dl.GetAttribute("inputs:color").Set((1.0, 1.0, 1.0))
            dome = stage.DefinePrim("/Lights/Dome", "DomeLight")
            dome.GetAttribute("inputs:intensity").Set(300.0)

            meta = build_arena(stage, args.arena_size, rng,
                               args.n_circles, args.n_rectangles,
                               args.n_capsules, args.n_triangles)

            half_l = args.robot_length / 2.0
            half_w = args.robot_width / 2.0
            try:
                sx, sy = sample_free_position(
                    rng, meta, half_l, half_w, args.arena_size)
            except RuntimeError:
                continue
            found_goal = False
            for _ in range(100):
                try:
                    gx, gy = sample_free_position(
                        rng, meta, half_l, half_w, args.arena_size)
                except RuntimeError:
                    break
                if math.hypot(sx - gx, sy - gy) > args.min_path_length * 0.5:
                    found_goal = True
                    break
            if not found_goal:
                continue

            planned_path = plan_path_for_scene(
                meta, sx, sy, gx, gy,
                args.arena_size, half_l, half_w, args.grid_resolution)
            if planned_path is not None:
                plen = compute_path_length(planned_path)
                if plen >= args.min_path_length:
                    print(f"  scene ok (attempt {scene_attempt + 1}, "
                          f"path={plen:.1f}m, {len(planned_path)} waypoints)")
                    break
                planned_path = None

        if planned_path is None:
            print("  SKIP: no valid scene found after 50 attempts")
            continue

        # Robot
        robot = IsaacRobot(stage, args.robot_height, args.cam_res,
                           robot_length=args.robot_length,
                           robot_width=args.robot_width)
        heading = math.atan2(planned_path[1][1] - planned_path[0][1],
                             planned_path[1][0] - planned_path[0][0])
        robot.set_pose(sx, sy, heading)

        path_total_len = compute_path_length(planned_path)
        final_gx, final_gy = float(planned_path[-1][0]), float(planned_path[-1][1])
        print(f"  start=({sx:.1f}, {sy:.1f})  "
              f"goal=({final_gx:.1f}, {final_gy:.1f})  "
              f"path={path_total_len:.1f}m")

        # Warm up renderer
        for _ in range(20):
            sim_app.update()
        rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
        sim_app.update()

        # ── Run episode with moving waypoint ──
        hx = None
        rec = Recorder(args.output_dir, ep, fps=int(1 / args.dt))
        collision = reached = False
        steps = 0
        v_accum, w_accum = [], []
        wp_along = min(args.segment_length, path_total_len)

        for step in range(args.max_steps):
            sim_app.update()

            # First step diag
            if step == 0 and ep == 0:
                raw_ann = robot.depth_ann.get_data()
                print(f"  [DIAG] annotator type={type(raw_ann)}")
                if isinstance(raw_ann, dict):
                    print(f"  [DIAG] keys={list(raw_ann.keys())}")
                elif hasattr(raw_ann, 'shape'):
                    print(f"  [DIAG] shape={raw_ann.shape} "
                          f"dtype={raw_ann.dtype} "
                          f"finite={np.isfinite(raw_ann).sum()}/{raw_ann.size}")

            raw_depth = robot.get_depth()
            rgb = robot.get_rgb()

            # Advance waypoint along path when robot gets close.
            # Keep it at least half of segment_length ahead; no projection needed.
            min_lead = args.segment_length * 0.5
            while wp_along < path_total_len:
                wp = interpolate_along_path(planned_path, wp_along)
                if math.hypot(robot.x - float(wp[0]),
                              robot.y - float(wp[1])) >= min_lead:
                    break
                wp_along = min(wp_along + 0.5, path_total_len)
            wp = interpolate_along_path(planned_path, wp_along)
            wp_x, wp_y = float(wp[0]), float(wp[1])
            progress_along_path = max(0.0, wp_along - args.segment_length)

            d16 = depth_to_policy_input(raw_depth,
                                         max_range=args.arena_size * 2)
            obs = build_obs(robot.x, robot.y, robot.theta, wp_x, wp_y)

            with torch.no_grad():
                d_t = torch.from_numpy(d16).float().unsqueeze(0).unsqueeze(0)
                o_t = torch.from_numpy(obs).float().unsqueeze(0)
                v_k, w_k, hx = policy(d_t, o_t, hx)
                v, w = float(v_k), float(w_k)

            v_accum.append(v)
            w_accum.append(w)

            if step < 5 or (step + 1) % 100 == 0:
                d_min, d_max, d_mean = d16.min(), d16.max(), d16.mean()
                d2final = math.hypot(robot.x - final_gx, robot.y - final_gy)
                print(f"  t={step:3d}  v={v:.3f} w={w:+.3f}  "
                      f"inv_d[{d_min:.2f},{d_mean:.2f},{d_max:.2f}]  "
                      f"progress={progress_along_path:.1f}/{path_total_len:.1f}m  "
                      f"d2goal={d2final:.1f}")
                if step < 3 and raw_depth is not None:
                    finite = raw_depth[np.isfinite(raw_depth)]
                    n_inf = (~np.isfinite(raw_depth)).sum()
                    if finite.size > 0:
                        pcts = np.percentile(finite, [5, 25, 50, 75, 95])
                        print(f"         raw shape={raw_depth.shape} "
                              f"inf={n_inf}/{raw_depth.size}  "
                              f"finite[{finite.min():.2f}..{finite.max():.2f}] "
                              f"p5/25/50/75/95="
                              f"{pcts[0]:.2f}/{pcts[1]:.2f}/{pcts[2]:.2f}/"
                              f"{pcts[3]:.2f}/{pcts[4]:.2f}")
                    else:
                        print(f"         raw_depth ALL inf/nan ({raw_depth.shape})")

            rec.add(rgb, raw_depth, robot.x, robot.y, robot.theta,
                    v=v, w=w, inv_depth=d16)
            robot.step_kinematics(v, w, args.dt)
            steps = step + 1

            if not is_position_clear(robot.x, robot.y, robot.theta,
                                      meta, half_l, half_w,
                                      args.arena_size):
                collision = True
                print(f"  step {step}: COLLISION "
                      f"({robot.x:.1f}, {robot.y:.1f})")
                break

            d2final = math.hypot(robot.x - final_gx, robot.y - final_gy)
            if d2final < args.goal_tolerance:
                reached = True
                print(f"  step {step}: REACHED FINAL GOAL  d={d2final:.2f}m")
                break

        avg_v = np.mean(v_accum) if v_accum else 0
        avg_w = np.mean(np.abs(w_accum)) if w_accum else 0
        total_dist = sum(abs(vi) * args.dt for vi in v_accum)
        print(f"  velocity stats: avg_v={avg_v:.4f} avg|w|={avg_w:.3f} "
              f"total_travel={total_dist:.2f}m  "
              f"progress={progress_along_path:.1f}/{path_total_len:.1f}m")

        fd = math.hypot(robot.x - final_gx, robot.y - final_gy)
        status = "GOAL" if reached else (
            "COLLISION" if collision else "TIMEOUT")
        results.append({
            "reached": reached, "collision": collision,
            "steps": steps, "final_dist": fd,
            "path_length": path_total_len,
            "progress": progress_along_path,
        })
        rec.save()
        rec.save_bev(meta, (final_gx, final_gy), args.arena_size,
                     args.robot_width, args.robot_length,
                     status, fd, planned_path=planned_path)
        rec.save_depth_vel(meta, (final_gx, final_gy), args.arena_size,
                           args.robot_width, args.robot_length,
                           status, fd)

        robot.destroy()
        print(f"  → {status}  d={fd:.2f}m  steps={steps}  "
              f"progress={progress_along_path:.1f}/{path_total_len:.1f}m")

    # ── Summary ──
    n = len(results)
    if n == 0:
        print("\n  No valid episodes completed.")
        sim_app.close()
        return
    succ = sum(r["reached"] for r in results)
    coll = sum(r["collision"] for r in results)
    to = n - succ - coll
    avg_progress = np.mean([r["progress"] / max(r["path_length"], 1e-3)
                            for r in results])
    print(f"\n{'=' * 60}")
    print(f"  Episodes:      {n}")
    print(f"  Success:       {succ}/{n}  ({100*succ/n:.1f}%)")
    print(f"  Collision:     {coll}/{n}  ({100*coll/n:.1f}%)")
    print(f"  Timeout:       {to}/{n}  ({100*to/n:.1f}%)")
    print(f"  Avg final_d:   "
          f"{np.mean([r['final_dist'] for r in results]):.2f}m")
    print(f"  Avg progress:  {100*avg_progress:.1f}% of path")
    print(f"  Avg steps:     {np.mean([r['steps'] for r in results]):.1f}")
    print(f"  Avg path_len:  "
          f"{np.mean([r['path_length'] for r in results]):.1f}m")
    print(f"{'=' * 60}")

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump({"n": n, "success": succ/n,
                   "collision": coll/n, "timeout": to/n,
                   "avg_progress_pct": avg_progress,
                   "episodes": results}, f, indent=2)
    print(f"Results → {args.output_dir}/")

    sim_app.close()


if __name__ == "__main__":
    main()
