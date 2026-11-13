// render.h — backend interface (CPU and CUDA)
#pragma once
#include <stdint.h>
#include <string>
#include "physics.h"

// CPU: threads = 1 -> single thread, threads <= 0 -> all OpenMP threads
void cpu_render(const RenderParams& p, uint32_t* out, int threads);
int cpu_max_threads();

// CUDA
bool gpu_init(std::string* err);
// renders into host buffer `out` (width*height). kernel_ms = pure kernel time (cudaEvent)
bool gpu_render(const RenderParams& p, uint32_t* out, float* kernel_ms);
void gpu_set_block(int bx, int by);
std::string gpu_name();
void gpu_shutdown();
