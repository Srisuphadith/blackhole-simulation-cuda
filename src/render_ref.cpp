// render_ref.cpp — trusted CPU reference renderer.
// Compiled with strict IEEE float math (-fno-fast-math -ffp-contract=off): no approximations,
// no reordering, no fused multiply-add. physics.h functions are `static`, so this file gets its
// own strict copy even though other files compile the same header with fast-math.
#include "render.h"

void cpu_render_reference(const RenderParams& p, uint32_t* out) {
#pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x)
            out[(size_t)y * p.width + x] = trace_pixel(x, y, p);
}

void cpu_step_counts(const RenderParams& p, int* steps) {
#pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x) {
            RayResult r = trace_ray(p.cam_pos, camera_ray_dir((float)x, (float)y, p), p);
            steps[(size_t)y * p.width + x] = r.steps;
        }
}
