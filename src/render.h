// render.h — backend interface (CPU and CUDA)
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string>
#include "physics.h"

// ---------------------------------------------------------------- CPU
// Benchmark CPU renderer (-O3 -ffast-math). threads = 1 -> single thread, <= 0 -> all threads.
void cpu_render(const RenderParams& p, uint32_t* out, int threads);
int cpu_max_threads();

// Trusted reference: same physics.h compiled with strict IEEE float math (no fast-math,
// no FMA contraction). Used only by --compare; multi-threaded so it stays quick.
void cpu_render_reference(const RenderParams& p, uint32_t* out);

// Ray step count per pixel (same CPU code), used by --warp-stats
void cpu_step_counts(const RenderParams& p, int* steps);

// ---------------------------------------------------------------- CUDA
// GPU variants (see kernels.h): 0 gpu-baseline, 1 gpu-fastmath, 2 gpu-tiled, 3 gpu (optimized)
enum { GPU_VARIANTS = 4 };
const char* gpu_variant_name(int variant);

struct GpuTiming {
    float kernel_ms;  // kernel only (cudaEvent)
    float copy_ms;    // device -> host copy of the image
};

struct GpuKernelStats {
    int registers, block_threads, blocks_per_sm, sm_count;
    float occupancy;  // theoretical, 0..1
};

bool gpu_init(std::string* err);
bool gpu_render(const RenderParams& p, uint32_t* out, int variant, GpuTiming* t);
uint32_t* gpu_alloc_pinned(size_t n);  // page-locked host memory (faster copies)
void gpu_free_pinned(uint32_t* p);
bool gpu_kernel_stats(int variant, GpuKernelStats* s);
std::string gpu_name();
void gpu_shutdown();
