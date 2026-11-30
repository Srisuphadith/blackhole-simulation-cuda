// render_cuda.cu — host side of the CUDA backend: device memory, timing, variant dispatch
#include <cstdio>
#include <cuda_runtime.h>
#include "kernels.h"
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

static uint32_t* d_buf = nullptr;
static size_t d_cap = 0;
static cudaEvent_t ev_start, ev_kernel, ev_copy;
static bool inited = false;
static std::string dev_name;
static int sm_count = 0;

static const char* kVariantNames[GPU_NUM_VARIANTS] = {"gpu-baseline", "gpu-fastmath", "gpu-tiled",
                                                      "gpu"};
const char* gpu_variant_name(int v) { return kVariantNames[v]; }

static KernelInfo variant_kernel(int v) {
    switch (v) {
        case GPU_BASELINE: return info_baseline();
        case GPU_FASTMATH: return info_fastmath_1d();
        default: return info_tiled();  // GPU_TILED and GPU_OPT share the kernel
    }
}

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
    sm_count = prop.multiProcessorCount;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_kernel));
    CUDA_CHECK(cudaEventCreate(&ev_copy));
    inited = true;
    return true;
}

std::string gpu_name() { return dev_name; }

bool gpu_render(const RenderParams& p, uint32_t* out, int variant, GpuTiming* t) {
    size_t n = (size_t)p.width * p.height;
    if (n > d_cap) {
        if (d_buf) cudaFree(d_buf);
        CUDA_CHECK(cudaMalloc(&d_buf, n * sizeof(uint32_t)));
        d_cap = n;
    }
    CUDA_CHECK(cudaEventRecord(ev_start));
    switch (variant) {
        case GPU_BASELINE: launch_baseline(p, d_buf); break;
        case GPU_FASTMATH: launch_fastmath_1d(p, d_buf); break;
        default: launch_tiled(p, d_buf); break;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_kernel));
    // `out` is pageable for the baseline variants and pinned (gpu_alloc_pinned) for GPU_OPT
    CUDA_CHECK(cudaMemcpy(out, d_buf, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_copy));
    CUDA_CHECK(cudaEventSynchronize(ev_copy));
    if (t) {
        CUDA_CHECK(cudaEventElapsedTime(&t->kernel_ms, ev_start, ev_kernel));
        CUDA_CHECK(cudaEventElapsedTime(&t->copy_ms, ev_kernel, ev_copy));
    }
    return true;
}

uint32_t* gpu_alloc_pinned(size_t n) {
    uint32_t* p = nullptr;
    if (cudaMallocHost(&p, n * sizeof(uint32_t)) != cudaSuccess) return nullptr;
    return p;
}
void gpu_free_pinned(uint32_t* p) {
    if (p) cudaFreeHost(p);
}

bool gpu_kernel_stats(int variant, GpuKernelStats* s) {
    KernelInfo k = variant_kernel(variant);
    cudaFuncAttributes a;
    CUDA_CHECK(cudaFuncGetAttributes(&a, k.func));
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k.func, k.block_threads, 0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    s->registers = a.numRegs;
    s->block_threads = k.block_threads;
    s->blocks_per_sm = blocks;
    s->occupancy = (float)(blocks * k.block_threads) / prop.maxThreadsPerMultiProcessor;
    s->sm_count = sm_count;
    return true;
}

void gpu_shutdown() {
    if (d_buf) cudaFree(d_buf);
    d_buf = nullptr;
    d_cap = 0;
    if (inited) {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_kernel);
        cudaEventDestroy(ev_copy);
    }
    inited = false;
}
