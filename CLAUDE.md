# CLAUDE.md

Notes for Claude Code when working on this project.

## Project goal

CPE 393 (GPU Programming) final project: real-time Schwarzschild black hole renderer using geodesic
ray tracing, accelerated with CUDA.
- Interactive: move the camera with WASD + mouse (X11/GLX window)
- A **baseline** CUDA kernel and an **optimized** one (with intermediate ablation steps), plus CPU
  versions. All of them must produce the same image within the stated tolerance.
- Grading needs: correctness vs. a trusted reference with a tolerance, at least one explained
  optimization, baseline vs. optimized on multiple sizes with repeated timings and profiler evidence,
  and a reproducible README. Submission due 2 Dec 2026.

## Environment

- GPU: **GTX 1050, 2 GB, Pascal `sm_61`**, 5 SMs; CPU: i7-14700K (28 threads)
- CUDA 12.4 from the Ubuntu package (`/usr/bin/nvcc`, headers in `/usr/include`), driver 580
- **The host compiler must be `g++-13`** (CUDA 12.4 doesn't support gcc 15, which is the default)
- No GLFW/GLEW/cmake → Xlib + GLX + legacy OpenGL, plain Makefile. Claude cannot run sudo (no
  password); the user can, so ask them to run root-only commands (e.g. `scripts/profile_metrics.sh`)
- Wayland desktop with XWayland (`DISPLAY=:0`); no `xdotool`, so key presses can't be automated
- Profiling limits: `ncu` does not support Pascal; `nsys` report import is broken (missing
  QdstrmImporter); nvprof hardware counters (`--metrics`) fail with
  `Internal profiling error 4211:27` even as root (tested with `scripts/profile_metrics.sh`). What works:
  `nvprof --print-gpu-summary`, `cuobjdump -sass`, ptxas `-v`, `compute-sanitizer`, `--warp-stats`.
- Python 3 has matplotlib and Pillow (use `python3`, not `python3 -I`, which hides user site-packages)

## Main commands

```bash
make                 # build -> build/blackhole (prints registers of baseline/optimized kernels)
make test            # test_physics + --compare (4 GPU variants + cpu-mt vs strict reference, 5 views)
make bench           # scripts/bench.sh (~3.5 min) -> results/bench.csv, summary.md, plots/
make profile         # scripts/profile.sh -> results/profile/ (nvprof, SASS, warp stats, occupancy, sanitizer)
make -C report       # IEEE report -> report/main.pdf (make -C report figures first if results changed)
./build/blackhole --screenshot results/shot.ppm   # convert to PNG with PIL, then Read to look at it
```

## Architecture

- `src/physics.h` is the **single source of truth** for physics and shading. Every function is
  `BH_HD` = `static __host__ __device__ inline` (nvcc) / `static inline` (g++). **Keep it `static`:**
  the header is compiled with different math flags in different files, and plain `inline` lets the
  linker merge them (the strict reference would silently use fast-math code).
- GPU variants (`src/kernels.h`), the ablation ladder:
  - `gpu-baseline`: `kernel_baseline.cu`, IEEE math (no fast-math), 1D 256-thread blocks
  - `gpu-fastmath`: `kernel_optimized.cu` (compiled with `--use_fast_math`), same 1D mapping
  - `gpu-tiled`: + 16×16 blocks where each warp traces an 8×4 pixel tile
  - `gpu` (optimized): tiled kernel + pinned host buffer (`cudaMallocHost`) for the D2H copy
- `src/render_cuda.cu`: host side; times kernel and copy separately with 3 cudaEvents.
- `src/render_ref.cpp`: trusted reference, compiled `-fno-fast-math -ffp-contract=off`.
- `src/render_cpu.cpp`: benchmark CPU renderer, `-O3 -march=native -ffast-math`, OpenMP dynamic schedule.
- `src/camera.h`: yaw/pitch camera, horizon guard r ≥ 1.3, `Camera::view(0..4)` = test inputs
  (default, close-up, edge-on, top-down, far).
- `src/main.cpp`: window/input, `--bench`, `--compare`, `--warp-stats`, `--screenshot`.
- `RenderParams` is a POD struct passed to kernels by value. g++ and nvcc must see the same layout.

## Physics / numbers

- Units `r_s = 1` (M = 0.5): horizon 1, photon sphere 1.5, ISCO 3, b_c = 3√3/2
- `a = -1.5 * h2 * x / |x|^5`, `h2 = |x × v|²` computed once per ray; RK4; `dt = 0.05 * r / |v|`
- The camera is a static observer: `static_to_coord_dir()` must stay (shadow size is otherwise ~2.5% off)
- `float` everywhere (FP64 on the GTX 1050 is ~32× slower), double only for test references

## Correctness rules

- Tolerance (stated in the README): mean |diff| < 0.5/255 and < 0.5% of pixels with |diff| > 8/255,
  vs. the strict reference, on all 5 views. A few pixels near the photon sphere legitimately differ
  (chaotic rays).
- Any new kernel variant must be added to `--compare` and pass on all views.

## Benchmark rules

- Same fixed scene for every backend (`Camera::view`, `time = 0`, `max_steps = 400`)
- Warm-up 5 GPU / 1 CPU frames; 200 / 20 / 3 timed frames; report mean, median, p95, std
- Kernel time (cudaEvent) is separate from frame time (kernel + D2H copy). Say which one is reported.
- **Never put numbers in README/docs that didn't come from `make bench` / `make profile`.** After a
  performance change, rerun and update README, docs/*.md and this file.
- Latest (1280×720, default view, median): baseline kernel 18.00 ms, optimized kernel 8.32 ms,
  frame 18.44 → 8.60 ms (2.14×); CPU-MT 9.3 fps, CPU-1T 0.46 fps

## Code style

- C++17; headers use `#pragma once`; every CUDA call goes through `CUDA_CHECK`
- No dependencies other than the CUDA runtime, Xlib, GLX/OpenGL, OpenMP (+ matplotlib/Pillow for
  plots and report figures, TeX Live for the report)
- Comments in English or Thai, identifiers in English
- Documentation (README, docs/, CLAUDE.md) is in English, written in a simple student-project style

## After changing code

1. `make` must have no new warnings; check the register counts it prints
2. `make test` must pass completely (physics + compare on 5 views)
3. If you change shading or the scene, render a screenshot and look at the actual image
4. If it affects performance: `make bench` and `make profile`, then update README, docs/ and
   report/main.tex (`make -C report figures && make -C report`), and check the report is still 4-6 pages
