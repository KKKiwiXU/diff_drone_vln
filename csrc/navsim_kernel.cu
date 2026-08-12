#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

namespace {

// =====================================================================
//  render_depth kernel — one thread per (batch, ray)
// =====================================================================
template <typename scalar_t>
__global__ void render_depth_cuda_kernel(
    torch::PackedTensorAccessor<scalar_t,2,torch::RestrictPtrTraits,size_t> output,
    const torch::PackedTensorAccessor<scalar_t,2,torch::RestrictPtrTraits,size_t> state,
    const torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> ray_dx,
    const torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> ray_dy,
    const torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> ray_dz,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> circles,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> rects,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> caps,
    const torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> tri_verts,
    const torch::PackedTensorAccessor<scalar_t,2,torch::RestrictPtrTraits,size_t> tri_active,
    scalar_t camera_height, scalar_t obstacle_height, scalar_t max_range, scalar_t arena_size,
    int n_circles, int n_rects, int n_caps, int n_tris)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int B = state.size(0);
    const int R = ray_dx.size(0);
    if (idx >= B * R) return;

    const int b = idx / R;
    const int r = idx % R;

    const scalar_t ox = state[b][0];
    const scalar_t oy = state[b][1];
    const scalar_t theta = state[b][2];
    const scalar_t ct = cos(theta);
    const scalar_t st = sin(theta);
    const scalar_t oz   = camera_height;
    const scalar_t h_obs = obstacle_height;
    const scalar_t mr   = max_range;
    const scalar_t as   = arena_size;

    const scalar_t ldx = ray_dx[r];
    const scalar_t ldy = ray_dy[r];
    const scalar_t ldz = ray_dz[r];
    const scalar_t wx = ct * ldx - st * ldy;
    const scalar_t wy = st * ldx + ct * ldy;
    const scalar_t wz = ldz;

    scalar_t depth = mr;

    // ---- pre-compute z-slab [0, h_obs] shared by all obstacle types ----
    const scalar_t wz_safe = (wz == static_cast<scalar_t>(0))
                             ? static_cast<scalar_t>(1e-8) : wz;
    const scalar_t t_z0c = -oz / wz_safe;
    const scalar_t t_zhc = (h_obs - oz) / wz_safe;
    const scalar_t z_in  = min(t_z0c, t_zhc);
    const scalar_t z_out = max(t_z0c, t_zhc);
    const scalar_t a_xy = wx * wx + wy * wy;

    // ---- ground plane (z = 0) -------------------------------------------
    if (wz < static_cast<scalar_t>(-1e-6)) {
        scalar_t gnd_t = -oz / wz;
        if (gnd_t > static_cast<scalar_t>(0.01))
            depth = min(depth, gnd_t);
    }

    // ---- cylinders (circles extruded) -----------------------------------
    for (int i = 0; i < n_circles; i++) {
        scalar_t cx = circles[b][i][0];
        scalar_t cy = circles[b][i][1];
        scalar_t cr = circles[b][i][2];
        if (cr <= static_cast<scalar_t>(0)) continue;

        scalar_t dx = ox - cx;
        scalar_t dy = oy - cy;
        scalar_t bc = static_cast<scalar_t>(2) * (wx * dx + wy * dy);
        scalar_t cc = dx * dx + dy * dy - cr * cr;
        scalar_t disc = bc * bc - static_cast<scalar_t>(4) * a_xy * cc;
        if (disc <= static_cast<scalar_t>(0)) continue;

        scalar_t sd   = sqrt(disc);
        scalar_t i2a  = static_cast<scalar_t>(1) /
                        (static_cast<scalar_t>(2) * a_xy + static_cast<scalar_t>(1e-8));
        scalar_t t_in  = (-bc - sd) * i2a;
        scalar_t t_out = (-bc + sd) * i2a;

        scalar_t comb_in  = max(t_in,  z_in);
        scalar_t comb_out = min(t_out, z_out);
        scalar_t t_hit = max(comb_in, static_cast<scalar_t>(0.01));
        if (comb_out >= t_hit && comb_out > static_cast<scalar_t>(0))
            depth = min(depth, t_hit);
    }

    // ---- oriented boxes (rectangles extruded) ---------------------------
    for (int i = 0; i < n_rects; i++) {
        scalar_t rcx   = rects[b][i][0];
        scalar_t rcy   = rects[b][i][1];
        scalar_t hw    = rects[b][i][2];
        scalar_t hh    = rects[b][i][3];
        scalar_t cos_r = rects[b][i][4];
        scalar_t sin_r = rects[b][i][5];
        if (hw <= static_cast<scalar_t>(0) || hh <= static_cast<scalar_t>(0)) continue;

        scalar_t dxr = ox - rcx;
        scalar_t dyr = oy - rcy;
        scalar_t lo_ox =  dxr * cos_r + dyr * sin_r;
        scalar_t lo_oy = -dxr * sin_r + dyr * cos_r;
        scalar_t lo_dx =  wx  * cos_r + wy  * sin_r;
        scalar_t lo_dy = -wx  * sin_r + wy  * cos_r;

        scalar_t sdx = (lo_dx == static_cast<scalar_t>(0))
                       ? static_cast<scalar_t>(1e-8) : lo_dx;
        scalar_t sdy = (lo_dy == static_cast<scalar_t>(0))
                       ? static_cast<scalar_t>(1e-8) : lo_dy;

        scalar_t t1x = (-hw - lo_ox) / sdx;
        scalar_t t2x = ( hw - lo_ox) / sdx;
        scalar_t t1y = (-hh - lo_oy) / sdy;
        scalar_t t2y = ( hh - lo_oy) / sdy;

        scalar_t tmin = max(max(min(t1x, t2x), min(t1y, t2y)), z_in);
        scalar_t tmax = min(min(max(t1x, t2x), max(t1y, t2y)), z_out);
        scalar_t t_entry = max(tmin, static_cast<scalar_t>(0.01));
        if (tmax >= t_entry && tmax > static_cast<scalar_t>(0))
            depth = min(depth, t_entry);
    }

    // ---- capsule prisms -------------------------------------------------
    for (int i = 0; i < n_caps; i++) {
        scalar_t ccx   = caps[b][i][0];
        scalar_t ccy   = caps[b][i][1];
        scalar_t hl    = caps[b][i][2];
        scalar_t cr    = caps[b][i][3];
        scalar_t cos_c = caps[b][i][4];
        scalar_t sin_c = caps[b][i][5];
        if (hl <= static_cast<scalar_t>(0) || cr <= static_cast<scalar_t>(0)) continue;

        scalar_t dxc = ox - ccx;
        scalar_t dyc = oy - ccy;
        scalar_t lo_ox =  dxc * cos_c + dyc * sin_c;
        scalar_t lo_oy = -dxc * sin_c + dyc * cos_c;
        scalar_t lo_dx =  wx  * cos_c + wy  * sin_c;
        scalar_t lo_dy = -wx  * sin_c + wy  * cos_c;

        scalar_t sdx = (lo_dx == static_cast<scalar_t>(0))
                       ? static_cast<scalar_t>(1e-8) : lo_dx;
        scalar_t sdy = (lo_dy == static_cast<scalar_t>(0))
                       ? static_cast<scalar_t>(1e-8) : lo_dy;

        // body rectangle [-hl, hl] x [-cr, cr] x z-slab
        scalar_t t1x = (-hl - lo_ox) / sdx;
        scalar_t t2x = ( hl - lo_ox) / sdx;
        scalar_t t1y = (-cr - lo_oy) / sdy;
        scalar_t t2y = ( cr - lo_oy) / sdy;

        scalar_t bmin = max(max(min(t1x, t2x), min(t1y, t2y)), z_in);
        scalar_t bmax = min(min(max(t1x, t2x), max(t1y, t2y)), z_out);
        scalar_t t_body = max(bmin, static_cast<scalar_t>(0.01));
        if (!(bmax >= t_body && bmax > static_cast<scalar_t>(0)))
            t_body = mr;

        // end-cap cylinder helpers (2D circle in local frame + z-slab)
        scalar_t a2d = lo_dx * lo_dx + lo_dy * lo_dy;

        // left cap at local (-hl, 0)
        scalar_t t_L = mr;
        {
            scalar_t offx = lo_ox + hl;
            scalar_t offy = lo_oy;
            scalar_t bc = static_cast<scalar_t>(2) * (lo_dx * offx + lo_dy * offy);
            scalar_t cc = offx * offx + offy * offy - cr * cr;
            scalar_t disc = bc * bc - static_cast<scalar_t>(4) * a2d * cc;
            if (disc > static_cast<scalar_t>(0)) {
                scalar_t sd  = sqrt(disc);
                scalar_t i2a = static_cast<scalar_t>(1) /
                               (static_cast<scalar_t>(2) * a2d + static_cast<scalar_t>(1e-8));
                scalar_t cin  = max((-bc - sd) * i2a, z_in);
                scalar_t cout = min((-bc + sd) * i2a, z_out);
                scalar_t t = max(cin, static_cast<scalar_t>(0.01));
                if (cout >= t && cout > static_cast<scalar_t>(0))
                    t_L = t;
            }
        }
        // right cap at local (+hl, 0)
        scalar_t t_R = mr;
        {
            scalar_t offx = lo_ox - hl;
            scalar_t offy = lo_oy;
            scalar_t bc = static_cast<scalar_t>(2) * (lo_dx * offx + lo_dy * offy);
            scalar_t cc = offx * offx + offy * offy - cr * cr;
            scalar_t disc = bc * bc - static_cast<scalar_t>(4) * a2d * cc;
            if (disc > static_cast<scalar_t>(0)) {
                scalar_t sd  = sqrt(disc);
                scalar_t i2a = static_cast<scalar_t>(1) /
                               (static_cast<scalar_t>(2) * a2d + static_cast<scalar_t>(1e-8));
                scalar_t cin  = max((-bc - sd) * i2a, z_in);
                scalar_t cout = min((-bc + sd) * i2a, z_out);
                scalar_t t = max(cin, static_cast<scalar_t>(0.01));
                if (cout >= t && cout > static_cast<scalar_t>(0))
                    t_R = t;
            }
        }
        depth = min(depth, min(t_body, min(t_L, t_R)));
    }

    // ---- triangular prisms (3 half-planes + z-slab) ---------------------
    for (int i = 0; i < n_tris; i++) {
        if (tri_active[b][i] <= static_cast<scalar_t>(0)) continue;

        scalar_t t_enter = static_cast<scalar_t>(-1e8);
        scalar_t t_exit  = static_cast<scalar_t>(1e8);
        bool valid = true;

        for (int ei = 0; ei < 3 && valid; ei++) {
            int ni = (ei + 1) % 3;
            scalar_t ax = tri_verts[b][i][ei][0];
            scalar_t ay = tri_verts[b][i][ei][1];
            scalar_t bx = tri_verts[b][i][ni][0];
            scalar_t by = tri_verts[b][i][ni][1];

            scalar_t ex = bx - ax;
            scalar_t ey = by - ay;
            scalar_t nx = -ey;          // inward normal (CCW)
            scalar_t ny =  ex;

            scalar_t d_val = nx * wx + ny * wy;
            scalar_t num   = nx * (ax - ox) + ny * (ay - oy);

            if (fabs(d_val) > static_cast<scalar_t>(1e-8)) {
                scalar_t t = num / d_val;
                if (d_val > static_cast<scalar_t>(0))
                    t_enter = max(t_enter, t);
                else
                    t_exit = min(t_exit, t);
            } else if (num < static_cast<scalar_t>(0)) {
                valid = false;
            }
        }
        if (!valid) continue;

        t_enter = max(t_enter, z_in);
        t_exit  = min(t_exit,  z_out);
        scalar_t t_hit = max(t_enter, static_cast<scalar_t>(0.01));
        if (t_exit >= t_hit && t_exit > static_cast<scalar_t>(0))
            depth = min(depth, t_hit);
    }

    // ---- walls (infinite-height vertical planes) ------------------------
    auto wall_test = [&](scalar_t wall_pos, scalar_t ray_comp, scalar_t ori_comp) {
        if (fabs(ray_comp) > static_cast<scalar_t>(1e-8)) {
            scalar_t t = (wall_pos - ori_comp) / ray_comp;
            if (t > static_cast<scalar_t>(0.01)) {
                scalar_t hz = oz + t * wz;
                if (hz >= static_cast<scalar_t>(0))
                    depth = min(depth, t);
            }
        }
    };
    wall_test( as, wx, ox);   // x = +arena_size
    wall_test(-as, wx, ox);   // x = -arena_size
    wall_test( as, wy, oy);   // y = +arena_size
    wall_test(-as, wy, oy);   // y = -arena_size

    // ---- inverse depth transform ----------------------------------------
    scalar_t dc = max(static_cast<scalar_t>(0.3), min(depth, static_cast<scalar_t>(24.0)));
    output[b][r] = static_cast<scalar_t>(3.0) / dc - static_cast<scalar_t>(0.6);
}

// =====================================================================
//  obstacle_distances kernel — one thread per batch element
//  Multi-point rectangular robot: evaluates raw obstacle SDF at N
//  sample points on the robot boundary and returns the global minimum.
//  Computes gradient (dd/dx, dd/dy, dd/dtheta) analytically.
// =====================================================================
template <typename scalar_t>
__global__ void obstacle_distances_cuda_kernel(
    torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> min_dist_out,
    torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> grad_x_out,
    torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> grad_y_out,
    torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> grad_theta_out,
    const torch::PackedTensorAccessor<scalar_t,2,torch::RestrictPtrTraits,size_t> state,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> circles,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> rects,
    const torch::PackedTensorAccessor<scalar_t,3,torch::RestrictPtrTraits,size_t> caps,
    const torch::PackedTensorAccessor<scalar_t,4,torch::RestrictPtrTraits,size_t> tri_verts,
    const torch::PackedTensorAccessor<scalar_t,2,torch::RestrictPtrTraits,size_t> tri_active,
    const torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> sample_lx,
    const torch::PackedTensorAccessor<scalar_t,1,torch::RestrictPtrTraits,size_t> sample_ly,
    scalar_t arena_size,
    int n_samples, int n_circles, int n_rects, int n_caps, int n_tris)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= state.size(0)) return;

    const scalar_t rx = state[b][0];
    const scalar_t ry = state[b][1];
    const scalar_t theta = state[b][2];
    const scalar_t ct = cos(theta);
    const scalar_t st = sin(theta);
    const scalar_t as = arena_size;
    const scalar_t INF = static_cast<scalar_t>(1e10);

    scalar_t best = INF;
    scalar_t best_gx = static_cast<scalar_t>(0);
    scalar_t best_gy = static_cast<scalar_t>(0);
    scalar_t best_lx_k = static_cast<scalar_t>(0);
    scalar_t best_ly_k = static_cast<scalar_t>(0);

    for (int k = 0; k < n_samples; k++) {
        const scalar_t lxk = sample_lx[k];
        const scalar_t lyk = sample_ly[k];
        const scalar_t x = rx + ct * lxk - st * lyk;
        const scalar_t y = ry + st * lxk + ct * lyk;

        // ── circles ──
        for (int i = 0; i < n_circles; i++) {
            scalar_t cx = circles[b][i][0];
            scalar_t cy = circles[b][i][1];
            scalar_t cr = circles[b][i][2];
            if (cr <= static_cast<scalar_t>(0)) continue;
            scalar_t dx = x - cx, dy = y - cy;
            scalar_t L = sqrt(dx * dx + dy * dy);
            scalar_t d = L - cr;
            if (d < best) {
                best = d;
                if (L > static_cast<scalar_t>(1e-8)) {
                    best_gx = dx / L; best_gy = dy / L;
                } else {
                    best_gx = static_cast<scalar_t>(0);
                    best_gy = static_cast<scalar_t>(0);
                }
                best_lx_k = lxk; best_ly_k = lyk;
            }
        }

        // ── rectangles ──
        for (int i = 0; i < n_rects; i++) {
            scalar_t rcx = rects[b][i][0], rcy = rects[b][i][1];
            scalar_t hw = rects[b][i][2], hh = rects[b][i][3];
            scalar_t cos_r = rects[b][i][4], sin_r = rects[b][i][5];
            if (hw <= static_cast<scalar_t>(0) || hh <= static_cast<scalar_t>(0)) continue;
            scalar_t dx = x - rcx, dy = y - rcy;
            scalar_t lx =  dx * cos_r + dy * sin_r;
            scalar_t ly = -dx * sin_r + dy * cos_r;
            scalar_t qx = fabs(lx) - hw, qy = fabs(ly) - hh;
            scalar_t ux = max(qx, static_cast<scalar_t>(0));
            scalar_t uy = max(qy, static_cast<scalar_t>(0));
            scalar_t outer = sqrt(ux * ux + uy * uy + static_cast<scalar_t>(1e-8));
            scalar_t inner = min(max(qx, qy), static_cast<scalar_t>(0));
            scalar_t d = outer + inner;
            if (d < best) {
                best = d;
                scalar_t d_dqx = ux / outer, d_dqy = uy / outer;
                scalar_t mx = max(qx, qy);
                if (mx < static_cast<scalar_t>(0)) {
                    if (qx >= qy) d_dqx += static_cast<scalar_t>(1);
                    else           d_dqy += static_cast<scalar_t>(1);
                }
                scalar_t slx = (lx >= static_cast<scalar_t>(0))
                               ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
                scalar_t sly = (ly >= static_cast<scalar_t>(0))
                               ? static_cast<scalar_t>(1) : static_cast<scalar_t>(-1);
                scalar_t d_dlx = d_dqx * slx, d_dly = d_dqy * sly;
                best_gx = d_dlx * cos_r + d_dly * (-sin_r);
                best_gy = d_dlx * sin_r + d_dly *   cos_r;
                best_lx_k = lxk; best_ly_k = lyk;
            }
        }

        // ── capsules ──
        for (int i = 0; i < n_caps; i++) {
            scalar_t ccx = caps[b][i][0], ccy = caps[b][i][1];
            scalar_t hl = caps[b][i][2], cap_r = caps[b][i][3];
            scalar_t cos_c = caps[b][i][4], sin_c = caps[b][i][5];
            if (hl <= static_cast<scalar_t>(0) || cap_r <= static_cast<scalar_t>(0)) continue;
            scalar_t dx = x - ccx, dy = y - ccy;
            scalar_t lx =  dx * cos_c + dy * sin_c;
            scalar_t ly = -dx * sin_c + dy * cos_c;
            scalar_t lx_c = max(-hl, min(hl, lx));
            scalar_t u = lx - lx_c;
            scalar_t w = sqrt(u * u + ly * ly + static_cast<scalar_t>(1e-8));
            scalar_t d = w - cap_r;
            if (d < best) {
                best = d;
                scalar_t du_dlx = (lx > hl || lx < -hl)
                                  ? static_cast<scalar_t>(1) : static_cast<scalar_t>(0);
                scalar_t d_dlx = (u / w) * du_dlx;
                scalar_t d_dly = ly / w;
                best_gx = d_dlx * cos_c + d_dly * (-sin_c);
                best_gy = d_dlx * sin_c + d_dly *   cos_c;
                best_lx_k = lxk; best_ly_k = lyk;
            }
        }

        // ── triangles ──
        for (int i = 0; i < n_tris; i++) {
            if (tri_active[b][i] <= static_cast<scalar_t>(0)) continue;
            scalar_t min_edge = INF;
            scalar_t egx = static_cast<scalar_t>(0), egy = static_cast<scalar_t>(0);
            scalar_t cross_signs[3];
            for (int ei = 0; ei < 3; ei++) {
                int ni = (ei + 1) % 3;
                scalar_t ax = tri_verts[b][i][ei][0], ay = tri_verts[b][i][ei][1];
                scalar_t bx = tri_verts[b][i][ni][0], by = tri_verts[b][i][ni][1];
                scalar_t ex = bx - ax, ey = by - ay;
                scalar_t dxv = x - ax, dyv = y - ay;
                scalar_t elen2 = ex * ex + ey * ey;
                scalar_t t_proj = max(static_cast<scalar_t>(0),
                                  min(static_cast<scalar_t>(1),
                                      (dxv * ex + dyv * ey) /
                                      max(elen2, static_cast<scalar_t>(1e-8))));
                scalar_t cpx = ax + t_proj * ex, cpy = ay + t_proj * ey;
                scalar_t px = x - cpx, py = y - cpy;
                scalar_t de = sqrt(px * px + py * py + static_cast<scalar_t>(1e-8));
                if (de < min_edge) { min_edge = de; egx = px / de; egy = py / de; }
                cross_signs[ei] = ex * dyv - ey * dxv;
            }
            bool ins = (cross_signs[0] >= 0 && cross_signs[1] >= 0 && cross_signs[2] >= 0)
                    || (cross_signs[0] <= 0 && cross_signs[1] <= 0 && cross_signs[2] <= 0);
            scalar_t d = ins ? -min_edge : min_edge;
            scalar_t tgx = ins ? -egx : egx;
            scalar_t tgy = ins ? -egy : egy;
            if (d < best) {
                best = d; best_gx = tgx; best_gy = tgy;
                best_lx_k = lxk; best_ly_k = lyk;
            }
        }

        // ── walls ──
        {
            scalar_t d = as - x;
            if (d < best) { best = d; best_gx = static_cast<scalar_t>(-1); best_gy = static_cast<scalar_t>(0); best_lx_k = lxk; best_ly_k = lyk; }
        }
        {
            scalar_t d = as + x;
            if (d < best) { best = d; best_gx = static_cast<scalar_t>(1); best_gy = static_cast<scalar_t>(0); best_lx_k = lxk; best_ly_k = lyk; }
        }
        {
            scalar_t d = as - y;
            if (d < best) { best = d; best_gx = static_cast<scalar_t>(0); best_gy = static_cast<scalar_t>(-1); best_lx_k = lxk; best_ly_k = lyk; }
        }
        {
            scalar_t d = as + y;
            if (d < best) { best = d; best_gx = static_cast<scalar_t>(0); best_gy = static_cast<scalar_t>(1); best_lx_k = lxk; best_ly_k = lyk; }
        }
    }  // end sample loop

    // dd/dtheta via chain rule: d(sample_world)/dtheta
    // dwx/dtheta = -st*lx - ct*ly,  dwy/dtheta = ct*lx - st*ly
    scalar_t dwx_dt = -st * best_lx_k - ct * best_ly_k;
    scalar_t dwy_dt =  ct * best_lx_k - st * best_ly_k;

    min_dist_out[b]    = best;
    grad_x_out[b]      = best_gx;
    grad_y_out[b]      = best_gy;
    grad_theta_out[b]  = best_gx * dwx_dt + best_gy * dwy_dt;
}

} // anonymous namespace

// =====================================================================
//  C++ launcher functions
// =====================================================================

torch::Tensor render_depth_cuda(
    torch::Tensor state,
    torch::Tensor ray_dx, torch::Tensor ray_dy, torch::Tensor ray_dz,
    torch::Tensor circles, torch::Tensor rects, torch::Tensor caps,
    torch::Tensor tri_verts, torch::Tensor tri_active,
    float camera_height, float obstacle_height,
    float max_range, float arena_size)
{
    const int B = state.size(0);
    const int R = ray_dx.size(0);
    auto output = torch::empty({B, R}, state.options());

    const int threads = 256;
    const int blocks = (B * R + threads - 1) / threads;

    int nc = circles.size(1);
    int nr = rects.size(1);
    int nk = caps.size(1);
    int nt = tri_verts.size(1);

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "render_depth_cuda", ([&] {
        render_depth_cuda_kernel<scalar_t><<<blocks, threads>>>(
            output.packed_accessor<scalar_t,2,torch::RestrictPtrTraits,size_t>(),
            state.packed_accessor<scalar_t,2,torch::RestrictPtrTraits,size_t>(),
            ray_dx.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            ray_dy.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            ray_dz.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            circles.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
            rects.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
            caps.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
            tri_verts.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            tri_active.packed_accessor<scalar_t,2,torch::RestrictPtrTraits,size_t>(),
            static_cast<scalar_t>(camera_height),
            static_cast<scalar_t>(obstacle_height),
            static_cast<scalar_t>(max_range),
            static_cast<scalar_t>(arena_size),
            nc, nr, nk, nt);
    }));

    return output;
}

std::vector<torch::Tensor> obstacle_distances_cuda(
    torch::Tensor state,
    torch::Tensor circles, torch::Tensor rects, torch::Tensor caps,
    torch::Tensor tri_verts, torch::Tensor tri_active,
    torch::Tensor sample_lx, torch::Tensor sample_ly,
    float arena_size)
{
    const int B = state.size(0);
    auto opts = state.options();
    auto min_dist   = torch::empty({B}, opts);
    auto grad_x     = torch::empty({B}, opts);
    auto grad_y     = torch::empty({B}, opts);
    auto grad_theta = torch::empty({B}, opts);

    const int threads = 256;
    const int blocks = (B + threads - 1) / threads;

    int ns = sample_lx.size(0);
    int nc = circles.size(1);
    int nr = rects.size(1);
    int nk = caps.size(1);
    int nt = tri_verts.size(1);

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "obstacle_distances_cuda", ([&] {
        obstacle_distances_cuda_kernel<scalar_t><<<blocks, threads>>>(
            min_dist.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            grad_x.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            grad_y.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            grad_theta.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            state.packed_accessor<scalar_t,2,torch::RestrictPtrTraits,size_t>(),
            circles.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
            rects.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
            caps.packed_accessor<scalar_t,3,torch::RestrictPtrTraits,size_t>(),
            tri_verts.packed_accessor<scalar_t,4,torch::RestrictPtrTraits,size_t>(),
            tri_active.packed_accessor<scalar_t,2,torch::RestrictPtrTraits,size_t>(),
            sample_lx.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            sample_ly.packed_accessor<scalar_t,1,torch::RestrictPtrTraits,size_t>(),
            static_cast<scalar_t>(arena_size),
            ns, nc, nr, nk, nt);
    }));

    return {min_dist, grad_x, grad_y, grad_theta};
}
