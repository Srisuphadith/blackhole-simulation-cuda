// kernel_baseline.cu — BASELINE GPU kernel.
// A direct port of the CPU loop: one thread per pixel, 1D grid of 256-thread blocks over the
// row-major pixel index. Compiled WITHOUT --use_fast_math, so sqrtf, divisions, expf, powf, logf
// are IEEE-accurate (multi-instruction sequences on the GPU).
#include "kernels.h"

__global__ void trace_kernel_baseline(RenderParams p, uint32_t* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = p.width * p.height;
    if (i >= n) return;
    int x = i % p.width;  // a warp = 32 consecutive pixels of one row
    int y = i / p.width;
    out[i] = trace_pixel(x, y, p);
}

static const int kBlock = 256;

void launch_baseline(const RenderParams& p, uint32_t* d_out) {
    int n = p.width * p.height;
    trace_kernel_baseline<<<(n + kBlock - 1) / kBlock, kBlock>>>(p, d_out);
}

KernelInfo info_baseline() { return {(const void*)trace_kernel_baseline, kBlock}; }
