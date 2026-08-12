#!/usr/bin/env python3
"""Visualise 10 random scenes: BEV map + first-person depth image."""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrow, Polygon as MplPolygon, FancyBboxPatch
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diff_phys_vln.sim_env import SimpleNavEnv

N_SCENES = 10
OUT_DIR = Path("vis_depth_samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

env = SimpleNavEnv(batch_size=N_SCENES, device=torch.device("cpu"))
env.reset()
state = env.state  # (N, 3)
depth = env.render_depth(state)  # (N, 1, 12, 16) inverse depth

for i in range(N_SCENES):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: BEV ──
    ax = axes[0]
    ax.set_aspect("equal")
    S = env.arena_size
    ax.set_xlim(-S, S)
    ax.set_ylim(-S, S)
    ax.set_facecolor("#f0f0f0")
    ax.set_title(f"Scene {i} — BEV", fontsize=12)

    # Circles
    circ = env.circles[i].numpy()
    for j in range(env.n_circles):
        cx, cy, r = circ[j]
        if r > 0:
            ax.add_patch(Circle((cx, cy), r, fc="#4a90d9", ec="k", lw=0.5, alpha=0.7))

    # Rectangles
    rect = env.rectangles[i].numpy()
    for j in range(env.n_rectangles):
        cx, cy, hw, hh, angle = rect[j]
        if hw > 0:
            p = MplPolygon(
                [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)],
                closed=True, fc="#e8a838", ec="k", lw=0.5, alpha=0.7,
            )
            t = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
            p.set_transform(t)
            ax.add_patch(p)

    # Capsules
    cap = env.capsules[i].numpy()
    for j in range(env.n_capsules):
        cx, cy, hl, r, angle = cap[j]
        if hl > 0:
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            dx, dy = hl * cos_a, hl * sin_a
            ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="#d94a4a", lw=r * 20, solid_capstyle="round", alpha=0.7)

    # Triangles
    tri = env.triangles[i].numpy()
    tri_verts = env._tri_verts[i].numpy()  # (J, 3, 2)
    for j in range(env.n_triangles):
        verts = tri_verts[j]  # (3, 2)
        if tri[j, 2] > 0:
            ax.add_patch(MplPolygon(verts, closed=True, fc="#59b359", ec="k", lw=0.5, alpha=0.7))

    # Robot
    x, y, theta = state[i].numpy()
    ax.plot(x, y, "ro", ms=8, zorder=10)
    arr_len = 0.8
    ax.annotate("", xy=(x + arr_len * math.cos(theta), y + arr_len * math.sin(theta)),
                xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color="red", lw=2))

    # Goal
    gx, gy = env.goal[i].numpy()
    ax.plot(gx, gy, "g*", ms=14, zorder=10)

    # FOV cone
    h_half = env.h_fov / 2
    fov_len = 3.0
    for sign in [1, -1]:
        a = theta + sign * h_half
        ax.plot([x, x + fov_len * math.cos(a)], [y, y + fov_len * math.sin(a)],
                "r--", lw=0.8, alpha=0.5)

    ax.grid(True, alpha=0.3)

    # ── Right: Depth image ──
    ax2 = axes[1]
    d = depth[i, 0].numpy()  # (12, 16) inverse depth
    im = ax2.imshow(d, cmap="magma", aspect="auto", origin="upper")
    ax2.set_title(f"Scene {i} — Depth (inv)", fontsize=12)
    ax2.set_xlabel("horizontal pixel")
    ax2.set_ylabel("vertical pixel")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="inverse depth")

    fig.tight_layout()
    out_path = OUT_DIR / f"scene_{i:02d}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

print(f"\nAll {N_SCENES} scenes saved to {OUT_DIR}/")
