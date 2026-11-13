// render_cuda.cu — CUDA backend: one thread per pixel
#include <cstdio>
#include <cuda_runtime.h>
#include "render.h"

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),       \
                    __FILE__, __LINE__);                                              \
            return false;                                                             \
        }                                                                             \
    } while (0)

__global__ void trace_kernel(RenderParams p, uint32_t* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) return;
    out[(size_t)y * p.width + x] = trace_pixel(x, y, p);
}

static uint32_t* d_buf = nullptr;
static size_t d_cap = 0;
static cudaEvent_t ev0, ev1;
static bool inited = false;
static int blk_x = 16, blk_y = 8;
static std::string dev_name;

bool gpu_init(std::string* err) {
    if (inited) return true;
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n == 0) {
        if (err) *err = e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device";
        return false;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    dev_name = prop.name;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    inited = true;
    return true;
}

void gpu_set_block(int bx, int by) { blk_x = bx; blk_y = by; }
std::string gpu_name() { return dev_name; }

bool gpu_render(const RenderParams& p, uint32_t* out, float* kernel_ms) {
    size_t n = (size_t)p.width * p.height;
    if (n > d_cap) {
        if (d_buf) cudaFree(d_buf);
        CUDA_CHECK(cudaMalloc(&d_buf, n * sizeof(uint32_t)));
        d_cap = n;
    }
    dim3 block(blk_x, blk_y);
    dim3 grid((p.width + blk_x - 1) / blk_x, (p.height + blk_y - 1) / blk_y);
    CUDA_CHECK(cudaEventRecord(ev0));
    trace_kernel<<<grid, block>>>(p, d_buf);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaMemcpy(out, d_buf, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (kernel_ms) CUDA_CHECK(cudaEventElapsedTime(kernel_ms, ev0, ev1));
    return true;
}

void gpu_shutdown() {
    if (d_buf) cudaFree(d_buf);
    d_buf = nullptr; d_cap = 0;
    if (inited) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
    inited = false;
}
