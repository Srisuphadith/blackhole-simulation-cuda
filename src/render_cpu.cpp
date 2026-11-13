// render_cpu.cpp — CPU backend (single thread or OpenMP)
#include <omp.h>
#include "render.h"

void cpu_render(const RenderParams& p, uint32_t* out, int threads) {
    int nt = threads > 0 ? threads : omp_get_max_threads();
    // dynamic scheduling: rows near the black hole are much more expensive
#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
    for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x)
            out[(size_t)y * p.width + x] = trace_pixel(x, y, p);
}

int cpu_max_threads() { return omp_get_max_threads(); }
