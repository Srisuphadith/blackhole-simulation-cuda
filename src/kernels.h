// kernels.h — launchers for the GPU kernel variants (implemented in kernel_*.cu)
//
// The variants form an ablation ladder, so each optimization can be measured on its own:
//   GPU_BASELINE  kernel_baseline.cu   IEEE-precise math, 1D mapping (256 threads, row-major pixels)
//   GPU_FASTMATH  kernel_optimized.cu  + fast-math intrinsics (--use_fast_math), same 1D mapping
//   GPU_TILED     kernel_optimized.cu  + 2D warp tiles: each warp traces an 8x4 pixel tile
//   GPU_OPT       = GPU_TILED kernel   + pinned host memory for the device->host copy (render_cuda.cu)
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>
#include "physics.h"

enum GpuVariant { GPU_BASELINE = 0, GPU_FASTMATH = 1, GPU_TILED = 2, GPU_OPT = 3, GPU_NUM_VARIANTS = 4 };

struct KernelInfo {
    const void* func;  // for cudaFuncGetAttributes / occupancy queries
    int block_threads;
};

void launch_baseline(const RenderParams& p, uint32_t* d_out);
KernelInfo info_baseline();

void launch_fastmath_1d(const RenderParams& p, uint32_t* d_out);
KernelInfo info_fastmath_1d();

void launch_tiled(const RenderParams& p, uint32_t* d_out);
KernelInfo info_tiled();
