"""
Asynchronous training visualizer for differentiable-physics VLN.

Runs a background thread that consumes visualization jobs from a queue
and writes multi-panel PNG figures to disk without blocking the training
loop.

Each figure has four panels:
  1. BEV (bird's-eye view): arena walls, obstacles (circles, rectangles,
     capsules, triangles), robot trajectory, start marker, goal marker,
     heading arrows.
  2. Linear velocity v(t).
  3. Angular velocity ω(t).
  4. Obstacle clearance distance d(t) with the safety threshold.
"""

import threading
import queue
from pathlib import Path
from dataclasses import dataclass

import numpy as np

import matplotlib
matplotlib.use("Agg")  # non-interactive backend – safe in threads
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from matplotlib.transforms import Affine2D


@dataclass
class VisJob:
    """All the data needed to draw one figure."""
    iteration: int
    # BEV
    trajectory: np.ndarray    # (T, 3) – [x, y, θ]
    circles: np.ndarray       # (N, 3) – [cx, cy, r]
    rectangles: np.ndarray    # (M, 5) – [cx, cy, hw, hh, angle]
    capsules: np.ndarray      # (K, 5) – [cx, cy, hl, r, angle]
    triangles: np.ndarray     # (J, 4) – [cx, cy, circumradius, angle]
    goal: np.ndarray          # (2,)
    arena_size: float
    robot_width: float
    robot_length: float
    # Velocity curves
    v_seq: np.ndarray         # (T,)
    w_seq: np.ndarray         # (T,)
    # Obstacle distance
    obs_dist: np.ndarray      # (T,)
    dt: float
    # Scene provenance (for debugging)
    scene_id: int | None = None
    batch_idx: int | None = None
    start_pos: np.ndarray | None = None   # (2,)
    final_dist: float | None = None
    collided: bool | None = None


class AsyncVisualizer:
    """Fire-and-forget training visualizer.

    Parameters
    ----------
    output_dir : str or Path
        Directory to write PNG files into.
    max_queue : int
        Maximum pending jobs.  If the queue is full the newest job is
        silently dropped so training is never blocked.
    """

    def __init__(self, output_dir: str = "vis_train", max_queue: int = 8):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------
    def submit(self, job: VisJob) -> None:
        """Enqueue a visualisation job (non-blocking, drops if full)."""
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            pass  # drop – training must not wait

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    # ------------------------------------------------------------------
    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._draw(job)
            except Exception as e:
                print(f"[Visualizer] error at iter {job.iteration}: {e}")

    # ------------------------------------------------------------------
    def _draw(self, job: VisJob) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        title_parts = [f"Iteration {job.iteration}"]
        if job.scene_id is not None:
            title_parts.append(f"scene={job.scene_id}")
        if job.batch_idx is not None:
            title_parts.append(f"batch[{job.batch_idx}]")
        if job.final_dist is not None:
            title_parts.append(f"final_d={job.final_dist:.2f}m")
        if job.collided is not None:
            title_parts.append("COLLIDED" if job.collided else "safe")
        fig.suptitle("  |  ".join(title_parts), fontsize=13, fontweight="bold")

        self._draw_bev(axes[0, 0], job)
        self._draw_velocity(axes[0, 1], job)
        self._draw_omega(axes[1, 0], job)
        self._draw_clearance(axes[1, 1], job)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        path = self.output_dir / f"iter_{job.iteration:06d}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)

    # ── Panel 1: BEV ──────────────────────────────────────────────────
    @staticmethod
    def _draw_bev(ax, job: VisJob) -> None:
        traj = job.trajectory
        s = traj[0]
        bev_title = f"BEV  start=({s[0]:.1f},{s[1]:.1f}) goal=({job.goal[0]:.1f},{job.goal[1]:.1f})"
        ax.set_title(bev_title, fontsize=10)
        ax.set_aspect("equal")
        a = job.arena_size
        # Arena boundary
        ax.plot([-a, a, a, -a, -a], [-a, -a, a, a, -a],
                "k-", linewidth=1.5, label="arena")

        # Circular obstacles
        circ_patches = []
        for i in range(job.circles.shape[0]):
            cx, cy, r = job.circles[i]
            circ_patches.append(plt.Circle((cx, cy), r))
        if circ_patches:
            col = PatchCollection(circ_patches, facecolor="#d9534f", alpha=0.5,
                                  edgecolor="#a94442", linewidth=0.6)
            ax.add_collection(col)

        # Rectangular obstacles (oriented)
        for i in range(job.rectangles.shape[0]):
            cx, cy, hw, hh, angle = job.rectangles[i]
            rect = plt.Rectangle((-hw, -hh), 2 * hw, 2 * hh,
                                 facecolor="#e67e22", alpha=0.5,
                                 edgecolor="#d35400", linewidth=0.6)
            t = Affine2D().rotate(angle).translate(cx, cy) + ax.transData
            rect.set_transform(t)
            ax.add_patch(rect)

        # Capsule obstacles (stadium shape)
        for i in range(job.capsules.shape[0]):
            cx, cy, hl, cr, angle = job.capsules[i]
            n_semi = 16
            th_L = np.linspace(np.pi / 2, 3 * np.pi / 2, n_semi)
            th_R = np.linspace(-np.pi / 2, np.pi / 2, n_semi)
            pts = np.vstack([
                np.column_stack([-hl + cr * np.cos(th_L), cr * np.sin(th_L)]),
                np.column_stack([ hl + cr * np.cos(th_R), cr * np.sin(th_R)]),
            ])
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            pts = pts @ rot.T + np.array([cx, cy])
            poly = plt.Polygon(pts, facecolor="#9b59b6", alpha=0.5,
                               edgecolor="#8e44ad", linewidth=0.6)
            ax.add_patch(poly)

        # Triangle obstacles (equilateral)
        for i in range(job.triangles.shape[0]):
            cx, cy, R_tri, angle = job.triangles[i]
            base = np.array([np.pi / 2, np.pi / 2 + 2 * np.pi / 3,
                             np.pi / 2 + 4 * np.pi / 3])
            verts = np.column_stack([
                cx + R_tri * np.cos(base + angle),
                cy + R_tri * np.sin(base + angle),
            ])
            poly = plt.Polygon(verts, facecolor="#1abc9c", alpha=0.5,
                               edgecolor="#16a085", linewidth=0.6)
            ax.add_patch(poly)

        T = traj.shape[0]

        # Trajectory coloured by time
        colors = plt.cm.viridis(np.linspace(0, 1, T))
        for i in range(T - 1):
            ax.plot(traj[i:i+2, 0], traj[i:i+2, 1],
                    color=colors[i], linewidth=1.2)

        # Start & goal
        ax.plot(traj[0, 0], traj[0, 1], "o", color="#0275d8",
                markersize=8, zorder=5, label="start")
        ax.plot(job.goal[0], job.goal[1], "*", color="#5cb85c",
                markersize=14, zorder=5, label="goal")

        # Heading arrows (every ~10% of trajectory)
        arrow_step = max(1, T // 10)
        for i in range(0, T, arrow_step):
            dx = np.cos(traj[i, 2]) * 0.4
            dy = np.sin(traj[i, 2]) * 0.4
            ax.annotate("", xy=(traj[i, 0] + dx, traj[i, 1] + dy),
                        xytext=(traj[i, 0], traj[i, 1]),
                        arrowprops=dict(arrowstyle="->", color=colors[i],
                                        lw=1.5))

        # Robot body at final position (rotated rectangle)
        final_heading = traj[-1, 2]
        robot_rect = plt.Rectangle(
            (-job.robot_length / 2, -job.robot_width / 2),
            job.robot_length, job.robot_width,
            facecolor="#0275d8", alpha=0.3, edgecolor="#0275d8",
            linewidth=1.0, linestyle="--")
        t_robot = (Affine2D().rotate(final_heading)
                   .translate(traj[-1, 0], traj[-1, 1]) + ax.transData)
        robot_rect.set_transform(t_robot)
        ax.add_patch(robot_rect)

        pad = 1.0
        ax.set_xlim(-a - pad, a + pad)
        ax.set_ylim(-a - pad, a + pad)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

    # ── Panel 2: Linear velocity ──────────────────────────────────────
    @staticmethod
    def _draw_velocity(ax, job: VisJob) -> None:
        t = np.arange(len(job.v_seq)) * job.dt
        ax.set_title("Linear Velocity  v(t)")
        ax.plot(t, job.v_seq, color="#0275d8", linewidth=1.0)
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("v (m/s)")
        ax.grid(True, alpha=0.3)

    # ── Panel 3: Angular velocity ─────────────────────────────────────
    @staticmethod
    def _draw_omega(ax, job: VisJob) -> None:
        t = np.arange(len(job.w_seq)) * job.dt
        ax.set_title("Angular Velocity  ω(t)")
        ax.plot(t, job.w_seq, color="#f0ad4e", linewidth=1.0)
        ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("ω (rad/s)")
        ax.grid(True, alpha=0.3)

    # ── Panel 4: Obstacle clearance ───────────────────────────────────
    @staticmethod
    def _draw_clearance(ax, job: VisJob) -> None:
        t = np.arange(len(job.obs_dist)) * job.dt
        ax.set_title("Obstacle Clearance  d(t)")
        ax.plot(t, job.obs_dist, color="#5cb85c", linewidth=1.0, label="clearance")
        ax.axhline(0, color="#d9534f", linewidth=1.2, linestyle="--", label="collision")
        ax.fill_between(t, job.obs_dist, 0,
                        where=(job.obs_dist < 0),
                        color="#d9534f", alpha=0.3)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("d (m)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
