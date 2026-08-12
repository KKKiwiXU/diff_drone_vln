#include <torch/extension.h>
#include <vector>

torch::Tensor render_depth_cuda(
    torch::Tensor state,
    torch::Tensor ray_dx, torch::Tensor ray_dy, torch::Tensor ray_dz,
    torch::Tensor circles, torch::Tensor rects, torch::Tensor caps,
    torch::Tensor tri_verts, torch::Tensor tri_active,
    float camera_height, float obstacle_height,
    float max_range, float arena_size);

std::vector<torch::Tensor> obstacle_distances_cuda(
    torch::Tensor state,
    torch::Tensor circles, torch::Tensor rects, torch::Tensor caps,
    torch::Tensor tri_verts, torch::Tensor tri_active,
    torch::Tensor sample_lx, torch::Tensor sample_ly,
    float arena_size);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("render_depth", &render_depth_cuda, "Batched 3-D ray-cast depth rendering (CUDA)");
    m.def("obstacle_distances", &obstacle_distances_cuda,
          "Min signed obstacle distance with analytic gradient (multi-point rect robot, CUDA)");
}
