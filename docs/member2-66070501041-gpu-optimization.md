# Member 2 — CUDA Kernels, Optimization and Profiling

**Name:** Phubordin Ramsiri (66070501041)
**My files:** [src/kernel_baseline.cu](../src/kernel_baseline.cu),
[src/kernel_optimized.cu](../src/kernel_optimized.cu), [src/kernels.h](../src/kernels.h), [Makefile](../Makefile),
[scripts/profile.sh](../scripts/profile.sh), [scripts/sass_stats.py](../scripts/sass_stats.py),
[scripts/occupancy_experiment.sh](../scripts/occupancy_experiment.sh),
[scripts/profile_metrics.sh](../scripts/profile_metrics.sh), and `--warp-stats` in `src/main.cpp`

> **How this part was made:** the code and this write-up were developed with an AI coding assistant
> (see *AI assistance* in the [README](../README.md#credits-and-references)). My role was to decide what
> this part should do, review the code and the results, and be able to explain it.

## My part in one sentence

I was responsible for the GPU kernels: first a simple baseline kernel, then an optimized kernel that is **2.1×
faster**, and the profiler evidence that explains *why* it is faster. (The host side,
memory and copies, timing and the pinned-memory optimization, is Adisorn's part, Member 3.)

---

## 1. Why this problem fits a GPU

Every pixel is an independent light ray. A 1280×720 image is **921,600** rays, and none of them
depends on another. A CPU has a few strong cores (28 threads on our i7-14700K). A GPU has many simple
ones (640 cores on the GTX 1050) that run thousands of threads at once. When the same small job
repeats almost a million times, the crowd of simple workers wins.

The work is **compute heavy**: one frame needs about **77 million RK4 steps** but writes only 3.7 MB
of output. So the speed depends on how fast we do math, not on memory.

## 2. Work mapping: one thread per pixel

Each thread computes its pixel from its block and thread index, calls Member 1's `trace_pixel()`, and
writes one 32-bit color. No shared memory or synchronization is needed, because rays don't interact.

## 3. The baseline kernel ([kernel_baseline.cu](../src/kernel_baseline.cu))

A direct port of the CPU loop:

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;   // 1D: 256 threads per block
int x = i % p.width, y = i / p.width;            // a warp = 32 pixels in one row
out[i] = trace_pixel(x, y, p);
```

It is compiled with normal settings, so all math is IEEE-accurate, and the image is copied back into
normal (pageable) memory. **18.00 ms per frame at 720p.**

## 4. The optimizations

They were added one at a time, and each step is kept as its own selectable version (`gpu-fastmath` →
`gpu-tiled` → `gpu`), so each effect can be measured on its own.

### Optimization 1 — fast-math intrinsics (the big one: 18.00 → 8.59 ms, 2.1×)

**The problem:** the inner loop is RK4. Each step evaluates the acceleration 4 times, and every
evaluation needs a **square root and a division**. The adaptive step size needs 2 more square roots
and a division. In IEEE mode the compiler can't use the GPU's fast hardware instructions for these,
because they are not exactly rounded. It generates a long instruction sequence with a separate "slow
path" branch for special cases.

**The fix:** the file [kernel_optimized.cu](../src/kernel_optimized.cu) is compiled with
`--use_fast_math`. Then `sqrtf` and `/` become single instructions on the **special function unit
(MUFU)**, and `expf/logf/powf` become the fast `__expf/__logf/__powf`.

**Evidence:** we counted the instructions in the compiled GPU machine code (SASS) with
`sass_stats.py`:

| | Baseline | Optimized |
|---|---|---|
| Total instructions | 2618 | 1093 (−58%) |
| Branches (BRA/SSY/SYNC/...) | 368 | 38 |
| Special function unit (MUFU) | 65 | 60 |
| Registers per thread | 53 | 39 |

There are 2.4× fewer instructions and almost 10× fewer branches, which matches the 2.1× speedup.

**The trade-off:** fast-math is slightly less accurate. That is why Member 1's `--compare` check
matters: the optimized image is still within tolerance of the strict reference on all 5 views (mean
difference ≤ 0.0011/255).

### Optimization 2 — 2D warp tiles (8.59 → 8.28 ms, another 3.6%; 7.4% in the close-up view)

**The problem:** a **warp** is 32 threads that run in lockstep. If one ray needs 300 steps and the
others need 80, the whole warp waits for the slow one and the other 31 threads sit idle. In the
baseline, a warp is a 32×1 strip of a row.

**The fix:** each warp now traces a compact **8×4 tile**. Pixels that are close together in 2D see
similar ray paths, so they need similar numbers of steps:

```cpp
// block = 256 threads = 8 warps covering 16x16 pixels
int x = blockIdx.x * 16 + (warp & 1) * 8 + (lane & 7);
int y = blockIdx.y * 16 + (warp >> 1) * 4 + (lane >> 3);
```

**Evidence:** `--warp-stats` counts the steps of every ray and computes the **SIMT efficiency**
(useful work ÷ 32 × the slowest ray in each warp):

| View | 32×1 warps | 8×4 warps | Kernel time 1D → tiled (from the `--warp-stats` run) |
|---|---|---|---|
| default | 96.90% | 98.91% | 8.42 → 8.05 ms |
| close-up | 94.70% | 98.13% | 11.06 → 10.32 ms |

The gain is bigger where ray lengths vary more (close-up), which is what the theory predicts.

### Optimization 3 — pinned host memory (by Member 3)

The third step is on the host side and is Adisorn's part: copying the image into pinned memory instead
of normal memory (copy 0.431 → 0.286 ms). See [Member 3's write-up](member3-66070501060-cpu-app-benchmark.md).

### Total: 2.14× at 720p, 2.08–2.32× across all 5 image sizes (frame time including the copy)

## 5. An experiment that did *not* help: occupancy

Occupancy is how many warps an SM keeps ready at once. The baseline gets 50% because it uses 53
registers, and the optimized kernel gets 75%. Could the speedup come from occupancy instead of fewer
instructions? We tested it ([occupancy_experiment.sh](../scripts/occupancy_experiment.sh)): capping
registers at 32 gives **100% occupancy but is slower** (8.05 → 8.28 ms). So the kernel is limited by
instruction throughput, not by waiting for memory, and the gain really comes from doing less work per
step.

In an early experiment (before the final kernels; not part of the scripts in the repo) we also tried
different block shapes (256×1, 16×8, 8×4). They differed by only a few percent, so we focused on the
warp-tile mapping instead.

## 6. Profiling: what we could and couldn't use

| Tool | Status on our GTX 1050 |
|---|---|
| Nsight Compute (`ncu`) | ✗ no longer supports Pascal GPUs ("No kernels were profiled") |
| Nsight Systems (`nsys`) | ✗ the Ubuntu package is missing its report importer |
| `nvprof` hardware counters | ✗ `Internal profiling error 4211:27`, as a normal user **and** as root |
| `nvprof` timeline | ✓ kernel and memcpy times |
| `cuobjdump -sass`, ptxas `-v` | ✓ instruction mix, registers |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | ✓ theoretical occupancy |
| Our own `--warp-stats` | ✓ SIMT efficiency, ray-steps per second |
| `compute-sanitizer` | ✓ 0 memory errors in all 4 kernels |

Because some tools were blocked, we combined the ones that work. `make profile` collects everything
into `results/profile/`. We also tried hardware counters with
[profile_metrics.sh](../scripts/profile_metrics.sh) (achieved occupancy, warp execution efficiency,
IPC). First it failed because the driver only allows counters for root (`RmProfilingAdminOnly=1`).
With sudo it still failed with the same internal error, so nvprof's counter collection does not work
on our GTX 1050 + driver 580. The error logs are kept in `results/profile/nvprof_metrics_*.txt`.

**nvprof timeline at 720p:** the kernel is 96–98% of GPU time in every version. Under the profiler:
baseline 17.56 ms → fast-math 8.41 → tiled 7.99 ms. Copy: 346 µs pageable → 274 µs pinned.

## 7. Build system ([Makefile](../Makefile))

- `-arch=sm_61` for the GTX 1050 (Pascal).
- **CUDA 12.4 doesn't support gcc 15** (our default compiler), so nvcc uses `-ccbin g++-13`.
- The baseline and optimized kernels are in **separate files** so they can be compiled with different
  flags. That's how one program can contain both versions for a fair comparison.
- `make` prints the registers of each kernel, so we notice if a change makes it worse.

## How my part connects to the others

- The kernels call Member 1's `trace_pixel()` without changing it. Member 1's `--compare` proves my optimized
  kernels still produce a correct image.
- Member 3's host code (`render_cuda.cu`) launches my kernels, times them with cudaEvents and copies
  the result back. Member 3's benchmark measures my kernels across 5 sizes. Member 3's `Tab` key lets us switch
  between my 4 versions live in the demo.

## What I learned

- How to map threads and warps to pixels, and how warp divergence costs time.
- That "precise" math is surprisingly expensive on a GPU, and how to check the accuracy trade-off.
- To test a performance theory (occupancy) with an experiment instead of assuming it.
- How to find profiling evidence when the usual tools are unavailable.
