# Member 3 — CUDA Host Side, CPU Version, App and Benchmarking

**Name:** Adisorn Parama (66070501060)
**My files:** [src/render_cuda.cu](../src/render_cuda.cu), [src/render_cpu.cpp](../src/render_cpu.cpp), [src/camera.h](../src/camera.h),
`run_interactive()` and `run_bench()` in [src/main.cpp](../src/main.cpp),
[scripts/bench.sh](../scripts/bench.sh), [scripts/summary.py](../scripts/summary.py),
[scripts/plot.py](../scripts/plot.py), [scripts/report_figures.sh](../scripts/report_figures.sh)

> **How this part was made:** the code and this write-up were developed with an AI coding assistant
> (see *AI assistance* in the [README](../README.md#credits-and-references)). My role was to decide what
> this part should do, review the code and the results, and be able to explain it.

## My part in one sentence

I was responsible for the CUDA host side (GPU memory, copies, timing, and the pinned-memory optimization), the CPU
version (single- and multi-threaded), the app you actually use (window, WASD/mouse, camera, live
switching between versions), and the benchmark that measures how fast every version is.

---

## 0. The CUDA host side ([render_cuda.cu](../src/render_cuda.cu))

Phubordin's part (Member 2) is the kernels, the code that runs *on* the GPU. My part is the code that runs
on the CPU and drives the GPU:

- **Device memory:** the output image buffer is allocated on the GPU once with `cudaMalloc` and only
  reallocated when the image size grows, so there is no allocation cost per frame.
- **Variant dispatch:** `gpu_render()` launches whichever kernel version is selected (baseline,
  fast-math, tiled), so the benchmark and the `Tab` key can switch versions with one number.
- **Timing with 3 CUDA events:** start → after the kernel → after the copy. This gives the *kernel
  time* and the *copy time* separately, measured by the GPU itself. CPU timers can't measure the
  kernel alone, because a kernel launch returns before the GPU is finished.
- **Error checking:** every CUDA call goes through a `CUDA_CHECK` macro. CUDA errors are silent by
  default, so without it a failed call would just give a black image.
- **Kernel statistics:** `gpu_kernel_stats()` asks CUDA for each kernel's register count and
  theoretical occupancy (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), which the benchmark prints.

### My optimization — pinned host memory (copy 0.431 → 0.286 ms at 720p, −34%)

After the kernel, the image (3.7 MB at 720p) is copied back to the CPU to display it. With normal
("pageable") memory, the operating system may move the memory around, so the GPU can't write into it
directly. The driver first copies into a hidden pinned buffer and then copies again on the CPU.

The optimized version allocates its image with `cudaMallocHost`, which gives **page-locked (pinned)**
memory. The GPU's copy engine can then write straight into it with DMA, in one step. nvprof confirms
it: device-to-host copy 346 µs (pageable) → 274 µs (pinned).

The kernel takes ~8 ms and the copy ~0.3 ms, so this is a small gain, but it costs nothing. A bigger
next step would be CUDA–OpenGL interop, where the kernel writes directly into the texture and there is
no copy at all.

## 1. The CPU renderer

```cpp
#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
for (int y = 0; y < p.height; ++y)
    for (int x = 0; x < p.width; ++x)
        out[y * p.width + x] = trace_pixel(x, y, p);   // Member 1's physics
```

Without the `#pragma` line, this is a normal loop over every pixel: the **single-thread** version
(`cpu`).

**OpenMP** splits the loop across CPU threads with one line. Our i7-14700K has 28 threads
(`cpu-mt`). The important choice was `schedule(dynamic, 4)`:
- Rows through the middle of the image (black hole + disk) are much slower than rows of empty space,
  because those rays loop around the black hole.
- If the rows were split evenly in advance, threads with "easy" rows would finish early and wait.
- With `dynamic, 4`, a thread that finishes grabs the next 4 rows, like a queue at a bank.

| Version | 1280×720 FPS | Speedup |
|---|---|---|
| `cpu` (1 thread) | 0.46 | 1× |
| `cpu-mt` (28 threads) | 9.3 | ~20× |

**Why only 20× with 28 threads?** The i7-14700K has 8 fast P-cores (16 threads with
Hyper-Threading; two threads on one core share its hardware) and 12 slower E-cores. It also lowers
its clock speed when all cores are busy.

The CPU version is compiled with `-O3 -march=native -ffast-math`, similar to the GPU's fast-math, so
the CPU-vs-GPU comparison is fair. (Member 1's strict *reference* is a separate file without
fast-math.)

## 2. The camera and the test views ([camera.h](../src/camera.h))

The camera works like a first-person game: a position, `yaw` (turn left/right) and `pitch` (look
up/down, limited to ±89°). From these the camera computes **forward**, **right** and **up** vectors, which
Member 1's code uses to aim a ray through each pixel. `move()` flies along these directions and stops
you from getting closer than r = 1.3, because flying into the horizon would break the math.

There are also **5 fixed camera views**. These are the "representative inputs" for testing and
benchmarking:

| View | Description | Why |
|---|---|---|
| default | r = 20, slightly above the disk | Standard benchmark view |
| close-up | r ≈ 7 | Heaviest: strong lensing fills the screen |
| edge-on | Almost in the disk plane | Thin disk, grazing rays |
| top-down | Looking down the axis | Disk seen face-on |
| far | Far away, mostly sky | Cheapest view |

`looking_at_origin()` computes the yaw/pitch that aims each view at the black hole.

## 3. The interactive app

### A window without the usual libraries

We had no admin rights to install GLFW/SDL, so the app uses **Xlib + GLX**, which were already on the
system. Each frame, the image is uploaded as an OpenGL texture and drawn as one rectangle. **VSync is
off**, otherwise FPS would be capped at 60 and we couldn't see the real speed (~106 FPS).

### Controls

| Key | Action |
|---|---|
| `W A S D`, `Q` / `E` | Move, down / up |
| Mouse drag or arrows | Look around |
| `Shift` | 3× faster |
| `Tab` | Switch: gpu → gpu-tiled → gpu-fastmath → gpu-baseline → cpu-mt → cpu |
| `1` `2` `3` | Quality low / medium / high |
| `Space`, `R`, `Esc` | Pause disk, reset camera, quit |

Problems solved in this part:
1. **Smooth movement:** the app stores which keys are held down and moves by `speed × time since last frame`,
   so the speed is the same at 100 FPS or 10 FPS.
2. **Fake key releases:** X11 sends fake release/press pairs while a key is held.
   `XkbSetDetectableAutoRepeat` turns that off.
3. **Teleporting on slow frames:** a single-thread CPU frame takes ~2 s. The time step is capped at
   0.1 s, so on a slow version you just move slowly.
4. **Stuck keys:** if the window loses focus while a key is held, all keys are cleared.

**The `Tab` key is the core of the demo:** the same scene is drawn by each version in turn, so the
audience can *see* the difference: about 106 FPS for the optimized GPU (measured in the window), and
from the benchmark about 53 FPS for the baseline GPU and 9 FPS on 28 CPU threads (a bit lower in the
window), and a slideshow on 1 thread. It works because all renderers share one interface
(`render.h`).

## 4. The benchmark

### How we measure ([main.cpp `run_bench()`](../src/main.cpp))

Measuring speed fairly is easy to get wrong, so the benchmark follows these rules:

1. **Same input for every version:** same camera view, same size, same 400 max steps, disk animation
   frozen at time 0.
2. **Headless:** no window, so drawing doesn't affect the timing.
3. **Warm-up:** the first frames are slow (GPU wake-up, memory allocation), so the benchmark skips 5 GPU frames
   and 1 CPU frame.
4. **Repeated timings:** 200 frames per GPU run, 20 for CPU-28T, 3 for CPU-1T (one frame can take
   5 s). It reports **mean, median, 95th percentile and standard deviation**.
5. **Two GPU times:** *kernel* (GPU work only, `cudaEvent`) and *frame* (kernel **plus** copying the
   image back to the CPU). Frame time is the fair one to compare with the CPU.

### What gets measured ([bench.sh](../scripts/bench.sh), `make bench`, ~3.5 minutes)

- All 4 GPU versions at **5 sizes**: 640×360, 1280×720, 1920×1080, 2560×1440, 3840×2160
- CPU 28 threads at 4 sizes, CPU 1 thread at 3 sizes (it's too slow for more)
- All GPU versions on the heavier close-up view at 1280×720

Results go to `results/bench.csv`. [summary.py](../scripts/summary.py) turns them into tables
(`results/summary.md`) and [plot.py](../scripts/plot.py) draws the 3 figures in `results/plots/`.
[report_figures.sh](../scripts/report_figures.sh) makes the one-column versions and the test-view images
used in the report (`report/figures/`).

### Results

| Resolution | CPU 1T | CPU 28T | GPU baseline | GPU optimized | Opt. vs baseline | Opt. vs CPU 28T |
|---|---|---|---|---|---|---|
| 640×360 | 1.84 fps | 34.6 | 198.7 | 461.3 | 2.32× | 13.3× |
| 1280×720 | 0.46 fps | 9.3 | 53.5 | 115.4 | 2.14× | 12.5× |
| 1920×1080 | 0.21 fps | 4.4 | 24.9 | 53.2 | 2.17× | 12.2× |
| 2560×1440 | — | 2.4 | 14.5 | 30.4 | 2.10× | 12.4× |
| 3840×2160 | — | — | 6.5 | 13.6 | 2.08× | — |

What we take from it:
- **"250× faster than the CPU" is not an honest headline.** That's against 1 of 28 threads. Against
  the whole CPU, the optimized GPU is about **12.5×** faster. That's still impressive for a cheap 2016
  GPU against a 2023 high-end CPU.
- The speedups stay almost constant across sizes, so the GPU is already fully busy even at 640×360.
- The timings are stable: at 720p the optimized GPU frame has a standard deviation of only 0.22 ms.

## How my part connects to the others

- My CPU renderer calls Member 1's `trace_pixel()`, the same as Member 2's kernels, so all versions
  draw the same picture (Member 1's `--compare` checks this).
- My 5 camera views are the inputs for Member 1's correctness check.
- My host code launches Member 2's kernels and times them.
- My benchmark produces the numbers that show Member 2's optimizations work. Member 2's profiling
  explains *why*.

## What I learned

- How the CPU drives the GPU: memory, copies, CUDA events, and why pinned memory is faster.
- Parallelizing a loop with OpenMP, and why load balancing matters when some rows are much harder.
- That more threads doesn't give proportionally more speed (P-cores vs E-cores, Hyper-Threading).
- How a real-time loop works (input → update → render → display) and why movement must use time, not frames.
- How to benchmark properly: warm-up, repeated timings, medians, and saying exactly what is timed.
