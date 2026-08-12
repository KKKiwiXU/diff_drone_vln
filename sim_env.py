"""
3-D perspective depth rendering environment for differentiable-physics VLN.

Obstacles are vertical extrusions (z=0 → obstacle_height) of 2-D shapes
(circles → cylinders, rectangles → boxes, capsules → 3-D capsules,
triangles → triangular prisms).  A pinhole-style depth camera at
``camera_height`` renders a proper 12×16 perspective depth image with both
horizontal and vertical field-of-view.

Kinematics remain 2-D (x, y, θ on the ground plane).  Collisions are
checked in 2-D.  Only ``render_depth`` uses full 3-D ray-casting.

IMPORTANT: render_depth and build_obs are run under torch.no_grad() —
gradients flow only through the kinematics path (policy → action →
kinematics → state → loss).
"""

import math
import os
import torch

# --------------- CUDA extension (optional, auto-JIT if needed) ---------------
try:
    import navsim_cuda
    _HAS_CUDA_EXT = True
except ImportError:
    try:
        from torch.utils.cpp_extension import load as _load_ext
        _dir = os.path.dirname(os.path.abspath(__file__))
        navsim_cuda = _load_ext(
            name="navsim_cuda",
            sources=[
                os.path.join(_dir, "csrc", "navsim.cpp"),
                os.path.join(_dir, "csrc", "navsim_kernel.cu"),
            ],
        )
        _HAS_CUDA_EXT = True
    except Exception:
        navsim_cuda = None  # type: ignore[assignment]
        _HAS_CUDA_EXT = False


class _ObstacleDistanceFn(torch.autograd.Function):
    """CUDA-accelerated min obstacle distance with analytic backward.

    Uses multi-point boundary sampling: evaluates raw obstacle SDF at N
    sample points on the robot rectangle and returns the global minimum.
    """

    @staticmethod
    def forward(ctx, state, circles, rects_packed, caps_packed,
                tri_verts, tri_active, sample_local_x, sample_local_y,
                arena_size):
        min_dist, gx, gy, gtheta = navsim_cuda.obstacle_distances(
            state.contiguous(), circles.contiguous(),
            rects_packed.contiguous(), caps_packed.contiguous(),
            tri_verts.contiguous(), tri_active.contiguous(),
            sample_local_x.contiguous(), sample_local_y.contiguous(),
            arena_size,
        )
        ctx.save_for_backward(gx, gy, gtheta)
        return min_dist

    @staticmethod
    def backward(ctx, grad_output):
        gx, gy, gtheta = ctx.saved_tensors
        grad_state = torch.zeros(
            grad_output.shape[0], 3,
            device=grad_output.device, dtype=grad_output.dtype,
        )
        grad_state[:, 0] = grad_output * gx
        grad_state[:, 1] = grad_output * gy
        grad_state[:, 2] = grad_output * gtheta
        return grad_state, None, None, None, None, None, None, None, None


class SimpleNavEnv:
    """Batched navigation environment with 3-D depth rendering.

    Parameters
    ----------
    batch_size, device, arena_size, n_circles, n_rectangles, n_capsules,
    n_triangles, max_speed : same as before.
    robot_width : float
        Robot body width perpendicular to heading (metres).
    robot_length : float
        Robot body length along heading (metres).
    camera_height : float
        Height of the depth camera above the ground (metres).
    h_fov : float
        Horizontal field-of-view of the depth camera (radians).
        Default matches IsaacSim depth cam (focal=10, aperture=36).
    v_fov : float
        Vertical field-of-view of the depth camera (radians).
        Default matches IsaacSim depth cam (160×120 resolution).
    obstacle_height : float
        Vertical extent of all obstacles (metres).  Obstacles span z ∈
        [0, obstacle_height].
    """

    def __init__(
        self,
        batch_size: int = 64,
        device: torch.device = torch.device("cuda"),
        arena_size: float = 10.0,
        n_circles: int = 25,
        n_rectangles: int = 10,
        n_capsules: int = 8,
        n_triangles: int = 7,
        robot_width: float = 0.5,
        robot_length: float = 0.7,
        max_speed: float = 1.0,
        camera_height: float = 0.5,
        h_fov: float = 2 * math.atan(1.8),
        v_fov: float = 2 * math.atan(1.35),
        obstacle_height: float = 2.0,
    ):
        self.B = batch_size
        self.device = device
        self.arena_size = arena_size
        self.n_circles = n_circles
        self.n_rectangles = n_rectangles
        self.n_capsules = n_capsules
        self.n_triangles = n_triangles
        self.robot_width = robot_width
        self.robot_length = robot_length
        half_w = robot_width / 2.0
        half_l = robot_length / 2.0
        self.robot_radius = math.sqrt(half_w ** 2 + half_l ** 2)
        self._sample_pts = torch.tensor([
            [-half_l, -half_w],
            [-half_l,  0.0   ],
            [-half_l,  half_w],
            [ 0.0,    -half_w],
            [ 0.0,     half_w],
            [ half_l, -half_w],
            [ half_l,  0.0   ],
            [ half_l,  half_w],
        ], dtype=torch.float32, device=device)  # (N, 2)
        self.max_speed = max_speed
        self.camera_height = camera_height
        self.h_fov = h_fov
        self.v_fov = v_fov
        self.obstacle_height = obstacle_height
        self.depth_h, self.depth_w = 12, 16
        self._render_h, self._render_w = 48, 64   # 4× oversampled
        self._pool_k = self._render_h // self.depth_h  # 4
        self.n_rays = self._render_h * self._render_w  # 3072

        self._max_range = arena_size * 2

        # 3-D ray direction grid – pinhole (perspective) projection
        # to match IsaacSim's UsdGeom.Camera behaviour.
        # Rendered at 48×64 then max-pooled to 12×16 (keeps nearest obstacle).
        half_h_tan = math.tan(h_fov / 2)
        half_v_tan = math.tan(v_fov / 2)
        u = torch.linspace(half_h_tan, -half_h_tan, self._render_w, device=device)
        v = torch.linspace(half_v_tan, -half_v_tan, self._render_h, device=device)
        vv, uu = torch.meshgrid(v, u, indexing="ij")  # (H, W)
        dirs = torch.stack([torch.ones_like(uu), uu, vv], dim=-1)  # (H, W, 3)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        self._ray_dx = dirs[..., 0].reshape(-1)   # (R,)
        self._ray_dy = dirs[..., 1].reshape(-1)
        self._ray_dz = dirs[..., 2].reshape(-1)

        self._wall_normals = torch.tensor(
            [[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float32, device=device
        )
        self._wall_offsets = torch.full(
            (4,), arena_size, dtype=torch.float32, device=device
        )

        # Base angles for equilateral-triangle vertices (CCW, first vertex up)
        self._tri_base_angles = torch.tensor(
            [math.pi / 2, math.pi / 2 + 2 * math.pi / 3,
             math.pi / 2 + 4 * math.pi / 3],
            device=device,
        )  # (3,)

    # ==================================================================
    #  obstacle precomputation (shared by reset and reset_from_data)
    # ==================================================================
    def _precompute_derived(self) -> None:
        """Re-derive cached per-obstacle fields from raw tensors."""
        self._obs_cx = self.circles[:, :, 0]
        self._obs_cy = self.circles[:, :, 1]
        self._obs_cr = self.circles[:, :, 2]

        self._rect_cx = self.rectangles[:, :, 0]
        self._rect_cy = self.rectangles[:, :, 1]
        self._rect_hw = self.rectangles[:, :, 2]
        self._rect_hh = self.rectangles[:, :, 3]
        self._rect_cos = torch.cos(self.rectangles[:, :, 4])
        self._rect_sin = torch.sin(self.rectangles[:, :, 4])

        self._cap_cx = self.capsules[:, :, 0]
        self._cap_cy = self.capsules[:, :, 1]
        self._cap_hl = self.capsules[:, :, 2]
        self._cap_r = self.capsules[:, :, 3]
        self._cap_cos = torch.cos(self.capsules[:, :, 4])
        self._cap_sin = torch.sin(self.capsules[:, :, 4])

        vert_angles = (
            self._tri_base_angles + self.triangles[:, :, 3:4]
        )
        R_tri = self.triangles[:, :, 2:3]
        vx = self.triangles[:, :, 0:1] + R_tri * torch.cos(vert_angles)
        vy = self.triangles[:, :, 1:2] + R_tri * torch.sin(vert_angles)
        self._tri_verts = torch.stack([vx, vy], dim=-1)

        # packed tensors for the CUDA extension
        if _HAS_CUDA_EXT:
            self._rects_cuda = torch.stack([
                self._rect_cx, self._rect_cy,
                self._rect_hw, self._rect_hh,
                self._rect_cos, self._rect_sin,
            ], dim=-1).contiguous()
            self._caps_cuda = torch.stack([
                self._cap_cx, self._cap_cy,
                self._cap_hl, self._cap_r,
                self._cap_cos, self._cap_sin,
            ], dim=-1).contiguous()
            self._tri_active = self.triangles[:, :, 2].contiguous()

    # ==================================================================
    #  reset  (random scene generation)
    # ==================================================================
    def reset(self) -> None:
        B, dev = self.B, self.device

        self.circles = torch.zeros(B, self.n_circles, 3, device=dev)
        if self.n_circles > 0:
            self.circles[:, :, 0] = (
                torch.rand(B, self.n_circles, device=dev) - 0.5
            ) * self.arena_size * 2
            self.circles[:, :, 1] = (
                torch.rand(B, self.n_circles, device=dev) - 0.5
            ) * self.arena_size * 2
            self.circles[:, :, 2] = (
                torch.rand(B, self.n_circles, device=dev) * 0.5 + 0.2
            )

        self.rectangles = torch.zeros(B, self.n_rectangles, 5, device=dev)
        if self.n_rectangles > 0:
            self.rectangles[:, :, 0] = (
                torch.rand(B, self.n_rectangles, device=dev) - 0.5
            ) * self.arena_size * 2
            self.rectangles[:, :, 1] = (
                torch.rand(B, self.n_rectangles, device=dev) - 0.5
            ) * self.arena_size * 2
            self.rectangles[:, :, 2] = (
                torch.rand(B, self.n_rectangles, device=dev) * 1.2 + 0.3
            )
            self.rectangles[:, :, 3] = (
                torch.rand(B, self.n_rectangles, device=dev) * 0.45 + 0.15
            )
            self.rectangles[:, :, 4] = (
                torch.rand(B, self.n_rectangles, device=dev) * math.pi
            )

        self.capsules = torch.zeros(B, self.n_capsules, 5, device=dev)
        if self.n_capsules > 0:
            self.capsules[:, :, 0] = (
                torch.rand(B, self.n_capsules, device=dev) - 0.5
            ) * self.arena_size * 2
            self.capsules[:, :, 1] = (
                torch.rand(B, self.n_capsules, device=dev) - 0.5
            ) * self.arena_size * 2
            self.capsules[:, :, 2] = (
                torch.rand(B, self.n_capsules, device=dev) * 1.5 + 0.5
            )
            self.capsules[:, :, 3] = (
                torch.rand(B, self.n_capsules, device=dev) * 0.25 + 0.15
            )
            self.capsules[:, :, 4] = (
                torch.rand(B, self.n_capsules, device=dev) * math.pi
            )

        self.triangles = torch.zeros(B, self.n_triangles, 4, device=dev)
        if self.n_triangles > 0:
            self.triangles[:, :, 0] = (
                torch.rand(B, self.n_triangles, device=dev) - 0.5
            ) * self.arena_size * 2
            self.triangles[:, :, 1] = (
                torch.rand(B, self.n_triangles, device=dev) - 0.5
            ) * self.arena_size * 2
            self.triangles[:, :, 2] = (
                torch.rand(B, self.n_triangles, device=dev) * 0.8 + 0.3
            )
            self.triangles[:, :, 3] = (
                torch.rand(B, self.n_triangles, device=dev) * 2 * math.pi
            )

        self._precompute_derived()
        self.margin = torch.rand(B, device=dev) * 0.2 + 0.1

        # Random start – resample until clear of obstacles
        self.state = torch.zeros(B, 3, device=dev)
        self.state[:, 2] = torch.rand(B, device=dev) * 2 * math.pi
        self.state[:, 0] = torch.rand(B, device=dev) * 2 - 1
        self.state[:, 1] = torch.rand(B, device=dev) * 2 - 1
        for _ in range(50):
            d = self.compute_obstacle_distances(self.state)
            bad = d < 0.1
            if not bad.any():
                break
            n_bad = bad.sum().item()
            self.state[bad, 0] = torch.rand(n_bad, device=dev) * 2 - 1
            self.state[bad, 1] = torch.rand(n_bad, device=dev) * 2 - 1

        # Random goal – resample until clear of obstacles
        self.goal = torch.zeros(B, 2, device=dev)
        self.goal[:, 0] = (
            torch.rand(B, device=dev) - 0.5
        ) * self.arena_size * 1.6
        self.goal[:, 1] = (
            torch.rand(B, device=dev) - 0.5
        ) * self.arena_size * 1.6
        goal_state = torch.zeros(B, 3, device=dev)
        goal_state[:, :2] = self.goal
        for _ in range(50):
            d = self.compute_obstacle_distances(goal_state)
            bad = d < 0
            if not bad.any():
                break
            n_bad = bad.sum().item()
            self.goal[bad, 0] = (
                torch.rand(n_bad, device=dev) - 0.5
            ) * self.arena_size * 1.6
            self.goal[bad, 1] = (
                torch.rand(n_bad, device=dev) - 0.5
            ) * self.arena_size * 1.6
            goal_state[bad, 0] = self.goal[bad, 0]
            goal_state[bad, 1] = self.goal[bad, 1]

    # ==================================================================
    #  reset_from_data  (load pre-generated scene batch)
    # ==================================================================
    def reset_from_data(self, data: dict) -> None:
        """Load a batch of pre-generated scenes.

        Parameters
        ----------
        data : dict with tensors
            circles (B, N, 3), rectangles (B, M, 5), capsules (B, K, 5),
            triangles (B, J, 4), states (B, 3), goals (B, 2), margins (B,).
        """
        dev = self.device
        self.circles = data["circles"]
        self.rectangles = data["rectangles"]
        self.capsules = data["capsules"]
        self.triangles = data["triangles"]
        self._precompute_derived()
        self.state = data["states"].clone()
        self.goal = data["goals"].clone()
        self.margin = data["margins"]

        a = self.arena_size - self.robot_radius - 0.05
        self.state[:, 0].clamp_(-a, a)
        self.state[:, 1].clamp_(-a, a)
        self.goal[:, 0].clamp_(-a, a)
        self.goal[:, 1].clamp_(-a, a)

        B = self.state.shape[0]
        min_clearance = 0.1

        # Resample start positions that penetrate obstacles
        for _ in range(50):
            d = self.compute_obstacle_distances(self.state)
            bad = d < min_clearance
            if not bad.any():
                break
            n_bad = bad.sum().item()
            self.state[bad, 0] = (torch.rand(n_bad, device=dev) - 0.5) * a * 2
            self.state[bad, 1] = (torch.rand(n_bad, device=dev) - 0.5) * a * 2
            self.state[bad, 2] = torch.rand(n_bad, device=dev) * 2 * math.pi

        # Resample goal positions that penetrate obstacles
        goal_state = torch.zeros(B, 3, device=dev)
        goal_state[:, :2] = self.goal
        for _ in range(50):
            d = self.compute_obstacle_distances(goal_state)
            bad = d < 0
            if not bad.any():
                break
            n_bad = bad.sum().item()
            self.goal[bad, 0] = (torch.rand(n_bad, device=dev) - 0.5) * a * 2
            self.goal[bad, 1] = (torch.rand(n_bad, device=dev) - 0.5) * a * 2
            goal_state[bad, :2] = self.goal[bad]

    # ==================================================================
    #  render_depth  (no_grad — 3-D perspective ray-casting)
    # ==================================================================
    @torch.no_grad()
    def render_depth(self, state: torch.Tensor) -> torch.Tensor:
        """Cast 3-D rays and return a perspective depth image (B, 1, 12, 16).

        Each pixel corresponds to a ray with both horizontal and vertical
        angle.  Obstacles are vertical extrusions of 2-D shapes and the
        ground plane (z=0) is also rendered.
        """
        B = state.shape[0]

        if _HAS_CUDA_EXT and state.is_cuda:
            inv = navsim_cuda.render_depth(
                state.contiguous(),
                self._ray_dx, self._ray_dy, self._ray_dz,
                self.circles.contiguous(),
                self._rects_cuda,
                self._caps_cuda,
                self._tri_verts.contiguous(),
                self._tri_active,
                self.camera_height, self.obstacle_height,
                self._max_range, self.arena_size,
            )
            inv = inv.reshape(B, 1, self._render_h, self._render_w)
            return torch.nn.functional.max_pool2d(inv, self._pool_k, self._pool_k)

        dev = state.device
        mr = self._max_range
        R = self.n_rays
        oz = self.camera_height
        h_obs = self.obstacle_height

        # --- transform local ray dirs → world frame --------------------
        theta = state[:, 2]                       # (B,)
        ct = torch.cos(theta).unsqueeze(1)        # (B, 1)
        st = torch.sin(theta).unsqueeze(1)
        ldx, ldy, ldz = self._ray_dx, self._ray_dy, self._ray_dz  # (R,)
        wx = ct * ldx - st * ldy                  # (B, R)
        wy = st * ldx + ct * ldy
        wz = ldz.unsqueeze(0).expand(B, R)

        ox = state[:, 0:1]                        # (B, 1)
        oy = state[:, 1:2]

        depth = torch.full((B, R), mr, device=dev)

        # --- ground plane (z = 0) -------------------------------------
        gnd_t = -oz / wz                          # may give ±inf for wz≈0
        valid = (wz < -1e-6) & (gnd_t > 0.01)
        depth = torch.where(valid, torch.minimum(depth, gnd_t), depth)

        # --- obstacle intersections ------------------------------------
        if self.n_circles > 0:
            depth = self._ray_cyl(ox, oy, oz, wx, wy, wz, depth, mr, h_obs)
        if self.n_rectangles > 0:
            depth = self._ray_box3d(ox, oy, oz, wx, wy, wz, depth, mr, h_obs)
        if self.n_capsules > 0:
            depth = self._ray_cap3d(ox, oy, oz, wx, wy, wz, depth, mr, h_obs)
        if self.n_triangles > 0:
            depth = self._ray_tri3d(ox, oy, oz, wx, wy, wz, depth, mr, h_obs)

        # --- walls (infinite-height vertical planes) -------------------
        pos = state[:, :2]
        ray_xy = torch.stack([wx, wy], dim=-1)           # (B, R, 2)
        pos_dot_n = pos @ self._wall_normals.T            # (B, 4)
        ray_dot_n = torch.einsum(
            "brd,wd->brw", ray_xy, self._wall_normals,
        )                                                  # (B, R, 4)
        t_w = (
            (self._wall_offsets - pos_dot_n).unsqueeze(1)
            / ray_dot_n.clamp(min=1e-8)
        )                                                  # (B, R, 4)
        hit_z_w = oz + t_w * wz.unsqueeze(2)
        t_w = torch.where((t_w > 0.01) & (hit_z_w >= 0), t_w, mr)
        depth = torch.minimum(depth, t_w.min(dim=2).values)

        inv = 3.0 / depth.clamp(0.3, 24.0) - 0.6
        inv = inv.reshape(B, 1, self._render_h, self._render_w)
        return torch.nn.functional.max_pool2d(inv, self._pool_k, self._pool_k)

    # ------------------------------------------------------------------
    #  3-D ray-intersection helpers  (all called under no_grad)
    # ------------------------------------------------------------------

    def _ray_cyl(self, ox, oy, oz, wx, wy, wz, depth, mr, h_obs):
        """Ray–cylinder (vertical extrusion of circles) with z-slab."""
        cx = self._obs_cx.unsqueeze(2)          # (B, N, 1)
        cy = self._obs_cy.unsqueeze(2)
        cr = self._obs_cr.unsqueeze(2)
        wx3 = wx.unsqueeze(1)                   # (B, 1, R)
        wy3 = wy.unsqueeze(1)
        wz3 = wz.unsqueeze(1)
        dx = ox.unsqueeze(1) - cx               # origin–centre
        dy = oy.unsqueeze(1) - cy

        # quadratic for XY circle
        a = wx3.square() + wy3.square()         # (B, 1, R)
        b = 2.0 * (wx3 * dx + wy3 * dy)         # (B, N, R)
        c = dx.square() + dy.square() - cr.square()
        disc = b.square() - 4.0 * a * c
        sqrt_d = disc.clamp(min=0).sqrt()
        inv2a = 1.0 / (2.0 * a + 1e-8)
        t_in  = (-b - sqrt_d) * inv2a           # entry
        t_out = (-b + sqrt_d) * inv2a           # exit

        # z-slab [0, h_obs]
        t_z0 = (0 - oz) / (wz3 + (wz3 == 0) * 1e-8)
        t_zh = (h_obs - oz) / (wz3 + (wz3 == 0) * 1e-8)
        t_z_in  = torch.minimum(t_z0, t_zh)
        t_z_out = torch.maximum(t_z0, t_zh)

        comb_in  = torch.maximum(t_in, t_z_in)
        comb_out = torch.minimum(t_out, t_z_out)
        t_hit = comb_in.clamp(min=0.01)
        valid = (comb_out >= t_hit) & (comb_out > 0) & (disc > 0) & (cr > 0)
        t_hit = torch.where(valid, t_hit, mr)
        return torch.minimum(depth, t_hit.min(dim=1).values)

    def _ray_box3d(self, ox, oy, oz, wx, wy, wz, depth, mr, h_obs):
        """Ray–box (vertical extrusion of oriented rectangle) 3-slab method."""
        cos_r = self._rect_cos.unsqueeze(2)     # (B, M, 1)
        sin_r = self._rect_sin.unsqueeze(2)
        dxr = ox.unsqueeze(1) - self._rect_cx.unsqueeze(2)
        dyr = oy.unsqueeze(1) - self._rect_cy.unsqueeze(2)
        wx3 = wx.unsqueeze(1)                   # (B, 1, R)
        wy3 = wy.unsqueeze(1)
        wz3 = wz.unsqueeze(1)

        loc_ox =  dxr * cos_r + dyr * sin_r
        loc_oy = -dxr * sin_r + dyr * cos_r
        loc_dx =  wx3 * cos_r + wy3 * sin_r     # (B, M, R)
        loc_dy = -wx3 * sin_r + wy3 * cos_r

        hw = self._rect_hw.unsqueeze(2)
        hh = self._rect_hh.unsqueeze(2)

        # x-slab
        t1x = (-hw - loc_ox) / (loc_dx + (loc_dx == 0) * 1e-8)
        t2x = ( hw - loc_ox) / (loc_dx + (loc_dx == 0) * 1e-8)
        # y-slab
        t1y = (-hh - loc_oy) / (loc_dy + (loc_dy == 0) * 1e-8)
        t2y = ( hh - loc_oy) / (loc_dy + (loc_dy == 0) * 1e-8)
        # z-slab [0, h_obs]
        dz_safe = wz3 + (wz3 == 0) * 1e-8
        t1z = (0 - oz) / dz_safe
        t2z = (h_obs - oz) / dz_safe

        tmin = torch.maximum(
            torch.maximum(torch.minimum(t1x, t2x), torch.minimum(t1y, t2y)),
            torch.minimum(t1z, t2z),
        )
        tmax = torch.minimum(
            torch.minimum(torch.maximum(t1x, t2x), torch.maximum(t1y, t2y)),
            torch.maximum(t1z, t2z),
        )
        t_entry = tmin.clamp(min=0.01)
        active = (hw > 0) & (hh > 0)
        hit = (tmax >= t_entry) & (tmax > 0) & active
        t_entry = torch.where(hit, t_entry, mr)
        return torch.minimum(depth, t_entry.min(dim=1).values)

    def _ray_cap3d(self, ox, oy, oz, wx, wy, wz, depth, mr, h_obs):
        """Ray–capsule prism (body slab + 2 end-cap cylinders), all with z-slab."""
        cos_c = self._cap_cos.unsqueeze(2)      # (B, K, 1)
        sin_c = self._cap_sin.unsqueeze(2)
        dxc = ox.unsqueeze(1) - self._cap_cx.unsqueeze(2)
        dyc = oy.unsqueeze(1) - self._cap_cy.unsqueeze(2)
        wx3 = wx.unsqueeze(1)
        wy3 = wy.unsqueeze(1)
        wz3 = wz.unsqueeze(1)

        loc_ox =  dxc * cos_c + dyc * sin_c
        loc_oy = -dxc * sin_c + dyc * cos_c
        loc_dx =  wx3 * cos_c + wy3 * sin_c
        loc_dy = -wx3 * sin_c + wy3 * cos_c

        hl = self._cap_hl.unsqueeze(2)
        cr = self._cap_r.unsqueeze(2)

        # shared z-slab [0, h_obs]
        dz_safe = wz3 + (wz3 == 0) * 1e-8
        tz0 = (0 - oz) / dz_safe
        tzh = (h_obs - oz) / dz_safe
        tz_in  = torch.minimum(tz0, tzh)
        tz_out = torch.maximum(tz0, tzh)

        # ── body rectangle [-hl, hl] × [-cr, cr] ──
        safe_dx = loc_dx + (loc_dx == 0) * 1e-8
        safe_dy = loc_dy + (loc_dy == 0) * 1e-8
        t1x = (-hl - loc_ox) / safe_dx
        t2x = ( hl - loc_ox) / safe_dx
        t1y = (-cr - loc_oy) / safe_dy
        t2y = ( cr - loc_oy) / safe_dy

        bmin = torch.maximum(
            torch.maximum(torch.minimum(t1x, t2x), torch.minimum(t1y, t2y)),
            tz_in,
        )
        bmax = torch.minimum(
            torch.minimum(torch.maximum(t1x, t2x), torch.maximum(t1y, t2y)),
            tz_out,
        )
        t_body = bmin.clamp(min=0.01)
        active_cap = (hl > 0) & (cr > 0)
        body_ok = (bmax >= t_body) & (bmax > 0) & active_cap
        t_body = torch.where(body_ok, t_body, mr)

        # ── helper for end-cap cylinder intersection ──
        def _cap_cyl(off_x, off_y):
            a = loc_dx.square() + loc_dy.square()
            b = 2.0 * (loc_dx * off_x + loc_dy * off_y)
            c = off_x.square() + off_y.square() - cr.square()
            disc = b.square() - 4.0 * a * c
            sd = disc.clamp(min=0).sqrt()
            inv2a = 1.0 / (2.0 * a + 1e-8)
            cin  = torch.maximum((-b - sd) * inv2a, tz_in)
            cout = torch.minimum((-b + sd) * inv2a, tz_out)
            t = cin.clamp(min=0.01)
            ok = (cout >= t) & (cout > 0) & (disc > 0) & active_cap
            return torch.where(ok, t, mr)

        t_L = _cap_cyl(loc_ox + hl, loc_oy)     # left cap
        t_R = _cap_cyl(loc_ox - hl, loc_oy)     # right cap

        cap_t = torch.minimum(torch.minimum(t_body, t_L), t_R)
        return torch.minimum(depth, cap_t.min(dim=1).values)

    def _ray_tri3d(self, ox, oy, oz, wx, wy, wz, depth, mr, h_obs):
        """Ray–triangular prism using half-plane intersection + z-slab.

        Each triangle edge defines a half-plane (inward normal).  The
        prism is the intersection of 3 half-planes + z-slab [0, h_obs].
        """
        B = depth.shape[0]
        R = self.n_rays
        dev = depth.device
        wx3 = wx.unsqueeze(1)                    # (B, 1, R)
        wy3 = wy.unsqueeze(1)
        wz3 = wz.unsqueeze(1)

        INF = torch.tensor(1e8, device=dev)

        t_enter = torch.full((B, self.n_triangles, R), -1e8, device=dev)
        t_exit  = torch.full((B, self.n_triangles, R),  1e8, device=dev)

        for ei in range(3):
            ni = (ei + 1) % 3
            ax = self._tri_verts[:, :, ei, 0].unsqueeze(2)   # (B, J, 1)
            ay = self._tri_verts[:, :, ei, 1].unsqueeze(2)
            bx = self._tri_verts[:, :, ni, 0].unsqueeze(2)
            by = self._tri_verts[:, :, ni, 1].unsqueeze(2)

            # edge direction and inward normal (CCW → left perpendicular)
            ex = bx - ax;  ey = by - ay
            nx = -ey;      ny = ex        # inward normal

            # d = dot(normal, ray_dir_xy)
            d = nx * wx3 + ny * wy3                           # (B, J, R)
            # signed distance from origin to half-plane boundary
            num = nx * (ax - ox.unsqueeze(1)) + ny * (ay - oy.unsqueeze(1))
            safe_d = d + (d.abs() < 1e-8) * 1e-8
            t = num / safe_d

            entering = d > 1e-8
            exiting  = d < -1e-8
            parallel_outside = (d.abs() <= 1e-8) & (num < 0)

            t_enter = torch.where(entering, torch.maximum(t_enter, t), t_enter)
            t_exit  = torch.where(exiting,  torch.minimum(t_exit,  t), t_exit)
            t_enter = torch.where(parallel_outside, INF, t_enter)

        # z-slab [0, h_obs]
        dz_safe = wz3 + (wz3 == 0) * 1e-8
        tz0 = (0 - oz) / dz_safe
        tzh = (h_obs - oz) / dz_safe
        tz_in  = torch.minimum(tz0, tzh)
        tz_out = torch.maximum(tz0, tzh)

        t_enter = torch.maximum(t_enter, tz_in)
        t_exit  = torch.minimum(t_exit,  tz_out)

        t_hit = t_enter.clamp(min=0.01)
        tri_R = self.triangles[:, :, 2].unsqueeze(2)  # (B, J, 1)
        valid = (t_exit >= t_hit) & (t_exit > 0) & (tri_R > 0)
        t_hit = torch.where(valid, t_hit, mr)

        return torch.minimum(depth, t_hit.min(dim=1).values)

    # ==================================================================
    #  compute_obstacle_distances  (differentiable!)
    # ==================================================================
    def compute_obstacle_distances(self, state: torch.Tensor) -> torch.Tensor:
        """Min signed distance from robot boundary to nearest obstacle/wall (B,).

        The robot is a rectangle; we evaluate obstacle SDF at N sample
        points on its boundary (transformed by the robot's pose) and
        return the minimum.

        NO @torch.no_grad() — gradients must flow through this so the
        collision loss back-propagates into the policy via kinematics.
        """
        if _HAS_CUDA_EXT and state.is_cuda:
            return _ObstacleDistanceFn.apply(
                state,
                self.circles,
                self._rects_cuda,
                self._caps_cuda,
                self._tri_verts,
                self._tri_active,
                self._sample_pts[:, 0].contiguous(),
                self._sample_pts[:, 1].contiguous(),
                self.arena_size,
            )

        # ── Transform sample points to world frame ──
        theta = state[:, 2:3]                          # (B, 1)
        cos_t = torch.cos(theta)                       # (B, 1)
        sin_t = torch.sin(theta)
        lx = self._sample_pts[:, 0]                    # (N,)
        ly = self._sample_pts[:, 1]
        sx = state[:, 0:1] + cos_t * lx - sin_t * ly  # (B, N)
        sy = state[:, 1:2] + sin_t * lx + cos_t * ly

        INF = torch.tensor(float("inf"), device=state.device)
        parts = []

        # ── Circles ──
        if self.n_circles > 0:
            # sx: (B, N, 1)  _obs_cx: (B, C) -> (B, 1, C)
            d_circ = (
                (sx.unsqueeze(2) - self._obs_cx.unsqueeze(1)).square()
                + (sy.unsqueeze(2) - self._obs_cy.unsqueeze(1)).square()
            ).sqrt() - self._obs_cr.unsqueeze(1)       # (B, N, C)
            active_c = (self._obs_cr > 0).unsqueeze(1)
            d_circ = torch.where(active_c, d_circ, INF)
            parts.append(d_circ.reshape(state.shape[0], -1))

        # ── Rectangles (box SDF) ──
        if self.n_rectangles > 0:
            dx = sx.unsqueeze(2) - self._rect_cx.unsqueeze(1)  # (B, N, M)
            dy = sy.unsqueeze(2) - self._rect_cy.unsqueeze(1)
            rc = self._rect_cos.unsqueeze(1)
            rs = self._rect_sin.unsqueeze(1)
            lx_r = dx * rc + dy * rs
            ly_r = -dx * rs + dy * rc
            qx = lx_r.abs() - self._rect_hw.unsqueeze(1)
            qy = ly_r.abs() - self._rect_hh.unsqueeze(1)
            d_rect = (
                qx.clamp(min=0).square() + qy.clamp(min=0).square() + 1e-8
            ).sqrt() + torch.max(qx, qy).clamp(max=0)
            active_r = ((self._rect_hw > 0) & (self._rect_hh > 0)).unsqueeze(1)
            d_rect = torch.where(active_r, d_rect, INF)
            parts.append(d_rect.reshape(state.shape[0], -1))

        # ── Capsules ──
        if self.n_capsules > 0:
            dx = sx.unsqueeze(2) - self._cap_cx.unsqueeze(1)
            dy = sy.unsqueeze(2) - self._cap_cy.unsqueeze(1)
            cc = self._cap_cos.unsqueeze(1)
            cs = self._cap_sin.unsqueeze(1)
            lx_c = dx * cc + dy * cs
            ly_c = -dx * cs + dy * cc
            lx_clamped = lx_c.clamp(-self._cap_hl.unsqueeze(1),
                                     self._cap_hl.unsqueeze(1))
            d_cap = (
                (lx_c - lx_clamped).square() + ly_c.square() + 1e-8
            ).sqrt() - self._cap_r.unsqueeze(1)
            active_k = ((self._cap_hl > 0) & (self._cap_r > 0)).unsqueeze(1)
            d_cap = torch.where(active_k, d_cap, INF)
            parts.append(d_cap.reshape(state.shape[0], -1))

        # ── Triangles ──
        if self.n_triangles > 0:
            J = self.n_triangles
            N = self._sample_pts.shape[0]
            d_tri = torch.full(
                (state.shape[0], N, J), float("inf"), device=state.device)
            cross_signs = []
            for ei in range(3):
                ni = (ei + 1) % 3
                ax_e = self._tri_verts[:, :, ei, 0].unsqueeze(1)  # (B,1,J)
                ay_e = self._tri_verts[:, :, ei, 1].unsqueeze(1)
                bx_e = self._tri_verts[:, :, ni, 0].unsqueeze(1)
                by_e = self._tri_verts[:, :, ni, 1].unsqueeze(1)
                ex = bx_e - ax_e
                ey = by_e - ay_e
                dx_v = sx.unsqueeze(2) - ax_e              # (B, N, J)
                dy_v = sy.unsqueeze(2) - ay_e
                e_len_sq = ex.square() + ey.square()
                t_proj = (
                    (dx_v * ex + dy_v * ey) / e_len_sq.clamp(min=1e-8)
                ).clamp(0, 1)
                dist_edge = (
                    (sx.unsqueeze(2) - (ax_e + t_proj * ex)).square()
                    + (sy.unsqueeze(2) - (ay_e + t_proj * ey)).square()
                    + 1e-8
                ).sqrt()
                d_tri = torch.minimum(d_tri, dist_edge)
                cross_signs.append(ex * dy_v - ey * dx_v)
            c0, c1, c2 = cross_signs
            inside = (
                ((c0 >= 0) & (c1 >= 0) & (c2 >= 0))
                | ((c0 <= 0) & (c1 <= 0) & (c2 <= 0))
            )
            d_tri = torch.where(inside, -d_tri, d_tri)
            active_t = (self.triangles[:, :, 2] > 0).unsqueeze(1)
            d_tri = torch.where(active_t, d_tri, INF)
            parts.append(d_tri.reshape(state.shape[0], -1))

        # ── Walls ──
        d_walls = torch.stack([
            self.arena_size - sx,
            self.arena_size + sx,
            self.arena_size - sy,
            self.arena_size + sy,
        ], dim=-1).reshape(state.shape[0], -1)         # (B, N*4)
        parts.append(d_walls)

        return torch.cat(parts, dim=-1).min(dim=1).values

    # ==================================================================
    #  build_obs / target_velocity  (observations, no_grad)
    # ==================================================================
    @torch.no_grad()
    def build_obs(self, state: torch.Tensor) -> torch.Tensor:
        """Non-visual observation: [dx_local, dy_local, dist, margin] (B, 4)."""
        dx_g = self.goal[:, 0] - state[:, 0]
        dy_g = self.goal[:, 1] - state[:, 1]
        theta = state[:, 2]
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        dx_l = cos_t * dx_g + sin_t * dy_g
        dy_l = -sin_t * dx_g + cos_t * dy_g
        dist = (dx_l.square() + dy_l.square() + 1e-8).sqrt()
        return torch.stack([dx_l, dy_l, dist, self.margin], dim=-1)

    @torch.no_grad()
    def target_velocity(self, state: torch.Tensor) -> torch.Tensor:
        """Desired velocity toward goal, capped by max_speed (B, 2)."""
        delta = self.goal - state[:, :2]
        dist = delta.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-6)
        return delta / dist * dist.clamp(max=self.max_speed)
