// kernel_optimized.cu — OPTIMIZED GPU kernels. This file is compiled WITH --use_fast_math.
//
// Optimization 1 — fast-math intrinsics (whole file):
//   The inner loop is RK4: 4 acceleration evaluations per step, each needing a sqrt and a division,
//   plus the adaptive step size (2 sqrt + 1 div). In IEEE mode each sqrtf / '/' becomes a long
//   correctly-rounded instruction sequence; with --use_fast_math they become single special-function
//   unit (MUFU) approximations (rsqrt / rcp), and expf/logf/powf use __expf/__logf/__powf.
//   Accuracy is checked against the strict CPU reference (`--compare`).
//
// Optimization 2 — 2D warp tiles (trace_kernel_tiled):
//   A warp executes in lockstep, so it runs as long as its slowest ray (max steps in the warp).
//   Neighbouring pixels in 2D have more similar ray paths than 32 pixels in one row, so giving each
//   warp a compact 8x4 tile reduces the wasted lanes (SIMT efficiency 96.9% -> 98.9%, `--warp-stats`).
#include "kernels.h"

// Same 1D mapping as the baseline, only the math flags differ (isolates optimization 1).
__global__ void trace_kernel_fastmath_1d(RenderParams p, uint32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = p.width * p.height;
    if (i >= n) return;
    out[i] = trace_pixel(i % p.width, i / p.width, p);
}

// Block = 256 threads = 8 warps covering a 16x16 pixel tile.
// Warp w covers the 8x4 sub-tile at ((w % 2) * 8, (w / 2) * 4); lane l -> (l % 8, l / 8).
static const int kTile = 16;
__global__ void __launch_bounds__(256) trace_kernel_tiled(RenderParams p, uint32_t* out) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int x = blockIdx.x * kTile + (warp & 1) * 8 + (lane & 7);
    int y = blockIdx.y * kTile + (warp >> 1) * 4 + (lane >> 3);
    if (x >= p.width || y >= p.height) return;
    out[(size_t)y * p.width + x] = trace_pixel(x, y, p);
}

void launch_fastmath_1d(const RenderParams& p, uint32_t* d_out) {
    int n = p.width * p.height;
    trace_kernel_fastmath_1d<<<(n + 255) / 256, 256>>>(p, d_out);
}

void launch_tiled(const RenderParams& p, uint32_t* d_out) {
    dim3 grid((p.width + kTile - 1) / kTile, (p.height + kTile - 1) / kTile);
    trace_kernel_tiled<<<grid, 256>>>(p, d_out);
}

KernelInfo info_fastmath_1d() { return {(const void*)trace_kernel_fastmath_1d, 256}; }
KernelInfo info_tiled() { return {(const void*)trace_kernel_tiled, 256}; }
