"""
Occupancy grid construction and A* path planning for 2-D arena.

The grid inflates all obstacles by the robot's circumscribed circle
radius (derived from robot_half_length and robot_half_width) so that
any grid-free cell is safe for the robot centre regardless of
orientation.  A* runs on the 8-connected grid and returns a
world-coordinate polyline path.
"""

import heapq
import math
from typing import Optional, Tuple

import numpy as np


# ── Occupancy grid construction ─────────────────────────────────────

def build_occupancy_grid(
    circles: np.ndarray,      # (N, 3)  [cx, cy, r]
    rectangles: np.ndarray,   # (M, 5)  [cx, cy, hw, hh, angle]
    capsules: np.ndarray,     # (K, 5)  [cx, cy, half_len, r, angle]
    triangles: np.ndarray,    # (J, 4)  [cx, cy, R, angle]
    arena_size: float,
    robot_half_length: float = 0.35,
    robot_half_width: float = 0.25,
    resolution: float = 0.1,
) -> Tuple[np.ndarray, float, float]:
    """Build a 2-D boolean occupancy grid (True = occupied).

    Obstacles are inflated by the robot's circumscribed circle radius
    ``sqrt(robot_half_length**2 + robot_half_width**2)`` to guarantee
    orientation-independent safety.

    Returns (grid, origin_x, origin_y) where origin is the world
    coordinate of cell (0, 0).
    """
    span = arena_size * 2
    n_cells = int(math.ceil(span / resolution))
    half = span / 2

    xs = np.linspace(-half + resolution / 2, half - resolution / 2, n_cells)
    ys = np.linspace(-half + resolution / 2, half - resolution / 2, n_cells)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")  # (nx, ny)

    grid = np.zeros((n_cells, n_cells), dtype=bool)

    inflate = math.sqrt(robot_half_length ** 2 + robot_half_width ** 2)

    # Circles
    for i in range(len(circles)):
        cx, cy, r = circles[i]
        if r <= 0:
            continue
        dist_sq = (gx - cx) ** 2 + (gy - cy) ** 2
        grid |= dist_sq < (r + inflate) ** 2

    # Rectangles (oriented box SDF)
    for i in range(len(rectangles)):
        cx, cy, hw, hh, angle = rectangles[i]
        if hw <= 0:
            continue
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        dx = gx - cx
        dy = gy - cy
        lx = dx * cos_a + dy * sin_a
        ly = -dx * sin_a + dy * cos_a
        qx = np.abs(lx) - hw
        qy = np.abs(ly) - hh
        dist = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + \
               np.minimum(np.maximum(qx, qy), 0)
        grid |= dist < inflate

    # Capsules (distance to line segment minus capsule radius)
    for i in range(len(capsules)):
        cx, cy, hl, cr, angle = capsules[i]
        if hl <= 0:
            continue
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        dx = gx - cx
        dy = gy - cy
        lx = dx * cos_a + dy * sin_a
        ly = -dx * sin_a + dy * cos_a
        lx_clamped = np.clip(lx, -hl, hl)
        dist = np.sqrt((lx - lx_clamped) ** 2 + ly ** 2)
        grid |= dist < (cr + inflate)

    # Triangles (equilateral, vertex-based)
    base_angles = np.array([math.pi / 2,
                            math.pi / 2 + 2 * math.pi / 3,
                            math.pi / 2 + 4 * math.pi / 3])
    for i in range(len(triangles)):
        cx, cy, R, angle = triangles[i]
        if R <= 0:
            continue
        verts = np.column_stack([
            cx + R * np.cos(base_angles + angle),
            cy + R * np.sin(base_angles + angle),
        ])  # (3, 2)
        min_edge_dist = np.full_like(gx, np.inf)
        cross_signs = []
        for ei in range(3):
            ni = (ei + 1) % 3
            ax_e, ay_e = verts[ei]
            bx_e, by_e = verts[ni]
            ex, ey = bx_e - ax_e, by_e - ay_e
            dx_v = gx - ax_e
            dy_v = gy - ay_e
            e_len_sq = ex ** 2 + ey ** 2
            t = np.clip((dx_v * ex + dy_v * ey) / max(e_len_sq, 1e-8), 0, 1)
            d_edge = np.sqrt((gx - (ax_e + t * ex)) ** 2 +
                             (gy - (ay_e + t * ey)) ** 2)
            min_edge_dist = np.minimum(min_edge_dist, d_edge)
            cross_signs.append(ex * dy_v - ey * dx_v)
        c0, c1, c2 = cross_signs
        inside = ((c0 >= 0) & (c1 >= 0) & (c2 >= 0)) | \
                 ((c0 <= 0) & (c1 <= 0) & (c2 <= 0))
        signed_dist = np.where(inside, -min_edge_dist, min_edge_dist)
        grid |= signed_dist < inflate

    # Walls
    grid |= (gx > arena_size - inflate) | (gx < -arena_size + inflate)
    grid |= (gy > arena_size - inflate) | (gy < -arena_size + inflate)

    return grid, -half + resolution / 2, resolution


def world_to_grid(x: float, y: float, origin: float, resolution: float,
                  n_cells: int) -> Tuple[int, int]:
    i = int((x - origin) / resolution)
    j = int((y - origin) / resolution)
    return max(0, min(n_cells - 1, i)), max(0, min(n_cells - 1, j))


def grid_to_world(i: int, j: int, origin: float, resolution: float) -> Tuple[float, float]:
    return origin + i * resolution, origin + j * resolution


# ── A* path planning ────────────────────────────────────────────────

_SQRT2 = math.sqrt(2)
_NEIGHBORS = [
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2),
]


def astar(grid: np.ndarray, start: Tuple[int, int],
          goal: Tuple[int, int]) -> Optional[list]:
    """A* on an 8-connected grid.  Returns list of (i, j) cells or None."""
    rows, cols = grid.shape
    si, sj = start
    gi, gj = goal

    if grid[si, sj] or grid[gi, gj]:
        return None

    def heuristic(i, j):
        di, dj = abs(i - gi), abs(j - gj)
        return _SQRT2 * min(di, dj) + abs(di - dj)

    open_set = [(heuristic(si, sj), 0.0, si, sj)]
    g_score = {(si, sj): 0.0}
    came_from = {}
    closed = set()

    while open_set:
        _, g, ci, cj = heapq.heappop(open_set)
        if (ci, cj) in closed:
            continue
        if ci == gi and cj == gj:
            path = [(gi, gj)]
            while (ci, cj) in came_from:
                ci, cj = came_from[(ci, cj)]
                path.append((ci, cj))
            path.reverse()
            return path
        closed.add((ci, cj))

        for di, dj, cost in _NEIGHBORS:
            ni, nj = ci + di, cj + dj
            if 0 <= ni < rows and 0 <= nj < cols and not grid[ni, nj]:
                if (ni, nj) in closed:
                    continue
                # diagonal safety: both adjacent cells must be free
                if di != 0 and dj != 0:
                    if grid[ci + di, cj] or grid[ci, cj + dj]:
                        continue
                ng = g + cost
                if ng < g_score.get((ni, nj), float("inf")):
                    g_score[(ni, nj)] = ng
                    came_from[(ni, nj)] = (ci, cj)
                    f = ng + heuristic(ni, nj)
                    heapq.heappush(open_set, (f, ng, ni, nj))

    return None


# ── Path utilities ──────────────────────────────────────────────────

def grid_path_to_world(path_cells: list, origin: float,
                       resolution: float) -> np.ndarray:
    """Convert list of (i, j) grid cells to (N, 2) world coordinates."""
    pts = np.array(path_cells, dtype=np.float64)
    pts = origin + pts * resolution
    return pts.astype(np.float32)


def _line_collision_free(grid: np.ndarray, origin: float,
                         resolution: float, n_cells: int,
                         x0: float, y0: float,
                         x1: float, y1: float) -> bool:
    """Check if the straight line (x0,y0)→(x1,y1) is free on the grid."""
    dist = math.hypot(x1 - x0, y1 - y0)
    n_samples = max(2, int(math.ceil(dist / (resolution * 0.5))))
    for k in range(n_samples + 1):
        t = k / n_samples
        x = x0 + t * (x1 - x0)
        y = y0 + t * (y1 - y0)
        i = max(0, min(n_cells - 1, int((x - origin) / resolution)))
        j = max(0, min(n_cells - 1, int((y - origin) / resolution)))
        if grid[i, j]:
            return False
    return True


def simplify_path_rdp(points: np.ndarray, epsilon: float = 0.15,
                       grid: Optional[np.ndarray] = None,
                       origin: Optional[float] = None,
                       resolution: Optional[float] = None) -> np.ndarray:
    """Ramer-Douglas-Peucker path simplification (iterative).

    When *grid*, *origin* and *resolution* are provided, each candidate
    simplified segment is additionally checked for collision on the
    inflated occupancy grid.  Segments that cut through occupied cells
    are kept unsimplified.
    """
    n = len(points)
    if n <= 2:
        return points

    n_cells = grid.shape[0] if grid is not None else 0
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True

    stack = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue

        p0, p1 = points[lo], points[hi]
        line_vec = p1 - p0
        line_len = np.linalg.norm(line_vec)
        if line_len < 1e-8:
            continue

        d_max = 0.0
        idx = lo + 1   # default split at lo+1 — guarantees a valid split even when d_max==0
        for i in range(lo + 1, hi):
            d = abs(np.cross(line_vec, p0 - points[i])) / line_len
            if d > d_max:
                d_max = d
                idx = i

        can_simplify = d_max <= epsilon
        if can_simplify and grid is not None:
            can_simplify = _line_collision_free(
                grid, origin, resolution, n_cells,
                float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))

        if not can_simplify:
            keep[idx] = True
            stack.append((lo, idx))
            stack.append((idx, hi))

    return points[keep]


def compute_path_length(path: np.ndarray) -> float:
    """Total Euclidean length of a polyline (N, 2)."""
    if len(path) < 2:
        return 0.0
    diffs = np.diff(path, axis=0)
    return float(np.sum(np.sqrt((diffs ** 2).sum(axis=1))))


def interpolate_along_path(path: np.ndarray, distance: float) -> np.ndarray:
    """Find the (x, y) point at a given distance along the polyline."""
    remaining = distance
    for i in range(len(path) - 1):
        seg = path[i + 1] - path[i]
        seg_len = np.linalg.norm(seg)
        if seg_len < 1e-8:
            continue
        if remaining <= seg_len:
            return path[i] + seg * (remaining / seg_len)
        remaining -= seg_len
    return path[-1].copy()


def split_path_into_segments(path: np.ndarray, segment_length: float = 4.0):
    """Split a polyline into segments of `segment_length` metres.

    Returns list of (start_xy, target_xy, heading) tuples.
    The last segment may be shorter than segment_length.
    """
    total = compute_path_length(path)
    if total < 0.1:
        return []

    segments = []
    d = 0.0
    while d < total - 0.05:
        end_d = min(d + segment_length, total)
        start_pt = interpolate_along_path(path, d)
        end_pt = interpolate_along_path(path, end_d)
        heading = math.atan2(end_pt[1] - start_pt[1],
                             end_pt[0] - start_pt[0])
        segments.append((start_pt, end_pt, heading))
        d = end_d
    return segments
