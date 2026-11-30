# Black Hole Simulation: CUDA vs CPU

**CPE 393 GPU Programming — Final Project**

This is our final project for GPU Programming. It renders a Schwarzschild (non-rotating) black hole
in real time by tracing light rays along their curved paths (null geodesics) through spacetime. The
scene has an accretion disk and a star background, and you can fly the camera around with
**WASD + mouse**.

**Project goal:** speed up the ray tracer with CUDA on a low-end GPU (GTX 1050). We compare a
straightforward **baseline CUDA kernel** with an **optimized kernel**, and both of them with a CPU
version, while making sure every version produces the same image.

![screenshot](results/screenshot.png)

---

## Team members and contributions

| Member | Role | Responsible for |
|---|---|---|
| Srisuphadith Rattanaprasert (66070501052) | Physics and correctness | Geodesic integrator and scene shading (`src/physics.h`), physics tests against general relativity (`tests/`), strict CPU reference renderer (`src/render_ref.cpp`), the `--compare` correctness check on 5 views |
| Phubordin Ramsiri (66070501041) | CUDA kernels and profiling | Baseline and optimized kernels (`src/kernel_*.cu`, `src/kernels.h`): fast-math and 8×4 warp tiles, Makefile, profiling (`scripts/profile.sh`, `sass_stats.py`, `--warp-stats`, occupancy experiment, `profile_metrics.sh`) |
| Adisorn Parama (66070501060) | CUDA host side, CPU version, app and benchmarking | CUDA host code (`src/render_cuda.cu`): device memory, cudaEvent timing, pinned-memory optimization; OpenMP CPU renderer (`src/render_cpu.cpp`), interactive window and controls, camera and test views (`src/camera.h`), benchmark harness (`--bench`, `scripts/bench.sh`, `summary.py`, `plot.py`, `report_figures.sh`) |

Each member's part is explained in detail (with the AI assistance noted below): [docs/team.md](docs/team.md),
[member 1](docs/member1-66070501052-physics.md), [member 2](docs/member2-66070501041-gpu-optimization.md),
[member 3](docs/member3-66070501060-cpu-app-benchmark.md).

---

## Technical report

The IEEE-format report is in [report/main.pdf](report/main.pdf) (LaTeX source: `report/main.tex`).

```bash
make -C report figures   # copy plots and test-view images from results/ (after make bench + make test)
make -C report           # build report/main.pdf (needs TeX Live: pdflatex, latexmk, IEEEtran)
```

---

## Results at a glance

All numbers are from [results/bench.csv](results/bench.csv) (`make bench`). Every version renders the
same scene with the same settings (`max_steps = 400`, default view).

### Baseline vs. optimized CUDA kernel

| Resolution | Baseline kernel | + fast-math | + warp tiles | Optimized kernel | Baseline frame | Optimized frame | Speedup (frame) |
|---|---|---|---|---|---|---|---|
| 640×360   | 4.89 ms   | 2.30 ms  | 2.07 ms  | 2.07 ms  | 5.04 ms   | 2.18 ms  | **2.32×** |
| 1280×720  | 18.00 ms  | 8.59 ms  | 8.28 ms  | 8.32 ms  | 18.44 ms  | 8.60 ms  | **2.14×** |
| 1920×1080 | 39.31 ms  | 18.67 ms | 17.87 ms | 17.87 ms | 40.20 ms  | 18.50 ms | **2.17×** |
| 2560×1440 | 67.43 ms  | 32.49 ms | 31.56 ms | 31.79 ms | 69.01 ms  | 32.90 ms | **2.10×** |
| 3840×2160 | 149.34 ms | 72.68 ms | 70.72 ms | 71.00 ms | 152.76 ms | 73.47 ms | **2.08×** |

Median times. "Kernel" is GPU time only, measured with `cudaEvent`. "Frame" also **includes the
device-to-host copy** of the image. In the heavier *close-up* view at 1280×720 the warp tiles help
more: 11.13 → 10.31 ms (−7.4%), with a total frame speedup of **2.24×**.

### CPU vs. GPU (frames per second, full frame including the copy)

| Resolution | CPU 1 thread | CPU 28 threads | GPU baseline | GPU optimized | Optimized vs CPU 1T | Optimized vs CPU 28T |
|---|---|---|---|---|---|---|
| 640×360   | 1.84 | 34.6 | 198.7 | 461.3 | 251× | 13.3× |
| 1280×720  | 0.46 | 9.3  | 53.5  | 115.4 | 250× | 12.5× |
| 1920×1080 | 0.21 | 4.4  | 24.9  | 53.2  | 256× | 12.2× |
| 2560×1440 | —    | 2.4  | 14.5  | 30.4  | —    | 12.4× |
| 3840×2160 | —    | —    | 6.5   | 13.6  | —    | —     |

(Single-thread CPU was only run up to 1080p because one 1080p frame already takes ~5 s.)

| Frame time vs. size | Effect of each optimization | FPS at 1280×720 |
|---|---|---|
| ![](results/plots/runtime_vs_size.png) | ![](results/plots/speedup_optimizations.png) | ![](results/plots/fps_1280x720.png) |

In the interactive window at 1280×720 (with OpenGL display) the optimized GPU version runs at about
**106 FPS**.

---

## Requirements

**Hardware we used**
- GPU: NVIDIA GeForce GTX 1050, 2 GB (Pascal, compute capability 6.1, 5 SMs, 640 CUDA cores)
- CPU: Intel Core i7-14700K (8 P-cores + 12 E-cores, 28 threads)

Other NVIDIA GPUs should work by setting their architecture, e.g. `make ARCH=sm_86` (we only tested
the GTX 1050).

**Software**
- Linux (tested on Ubuntu with Wayland/XWayland), NVIDIA driver 580
- CUDA Toolkit 12.4 (`nvcc`, `nvprof`, `cuobjdump`, `compute-sanitizer`)
- `g++-13`: CUDA 12.4 does not support gcc 15, so the Makefile uses g++-13 as the host compiler
- Xlib + GLX + OpenGL (`libx11-dev`, `libgl-dev`), OpenMP (`libgomp`). No GLFW/GLEW needed.
- Python 3 with `matplotlib` (tables and plots) and `Pillow` (report figures)

## Build and run

```bash
make                  # build -> build/blackhole (also prints registers per kernel)
./build/blackhole     # interactive window, optimized GPU kernel, 1280x720
```

Command-line options:

```bash
--backend B        gpu (optimized, default) | gpu-tiled | gpu-fastmath | gpu-baseline | cpu-mt | cpu
--res WxH          resolution (default 1280x720)
--view N           camera preset 0..4: default, close-up, edge-on, top-down, far
--steps N          max integration steps per ray (default 400)
--threads N        OpenMP threads for cpu-mt (default: all)
--bench            headless benchmark  (--frames N, --warmup N, --csv FILE)
--compare          check every GPU variant against the strict CPU reference
--warp-stats       SIMT efficiency of the thread mappings + GPU throughput
--screenshot F.ppm render one frame without a window
```

### Controls

| Key | Action |
|---|---|
| `W` / `S`, `A` / `D`, `Q` / `E` | Move forward/back, left/right, down/up |
| Mouse drag or arrow keys | Look around |
| `Shift` | Move 3× faster |
| `Tab` | Switch backend: gpu → gpu-tiled → gpu-fastmath → gpu-baseline → cpu-mt → cpu |
| `1` `2` `3` | Quality: low (half resolution) / medium / high (1000 steps) |
| `Space` / `R` / `Esc` | Pause the disk / reset the camera / quit |

The window title shows the backend, FPS, kernel time and the distance from the black hole.

---

## Test inputs

The program needs no input files. The "input" is the camera view and the image size, and all of
them are built in:

| `--view` | Name | Why we test it |
|---|---|---|
| 0 | default | The standard view used for benchmarks (camera at r = 20, slightly above the disk) |
| 1 | close-up | Camera at r ≈ 7, strong lensing fills the frame (heaviest view, most steps per ray) |
| 2 | edge-on | Camera almost in the disk plane: thin disk, many rays graze the disk |
| 3 | top-down | Looking down the spin axis: disk seen face-on, photon ring as a circle |
| 4 | far | Small black hole, mostly sky (cheapest view) |

Image sizes: 640×360, 1280×720, 1920×1080, 2560×1440, 3840×2160. The disk animation is frozen at
time 0 in all tests, so every run renders exactly the same scene.

## Verifying the results

```bash
make test
```

This runs two levels of checks.

**1. The physics is right** ([tests/test_physics.cpp](tests/test_physics.cpp)): the integrator is
compared with exact results from general relativity, computed in double precision.

| Test | Expected | Got |
|---|---|---|
| Critical impact parameter (shadow edge) 3√3/2 | 2.59808 | 2.59807 |
| Light bending for b = 4, 10, 20, 50, 100 vs. exact integral | e.g. b=10: 0.236136 rad | 0.236136 rad (all within 0.1%) |
| Einstein's weak-field limit 2r_s/b at b = 1000 | 0.002000 rad | 0.002003 rad |
| Photon sphere: circular orbit at r = 1.5 | drift 0 | 5.7e-6 |
| Conservation of angular momentum h | drift 0 | 9.7e-7 |
| Apparent shadow size from D = 20 and 6 | 0.126955 / 0.406378 rad | same to 6 decimals |
| Step size 0.05 vs. 10× smaller | — | 3.5e-4 rad |
| Camera basis, movement, horizon guard | — | pass |

**2. Every GPU version matches the trusted reference** (`--compare`, output in
[results/compare.txt](results/compare.txt)). The reference is the same `physics.h` compiled for the
CPU with **strict IEEE float math** (no fast-math, no fused multiply-add), in
[src/render_ref.cpp](src/render_ref.cpp). All 4 GPU variants and the CPU benchmark version are
compared with it on all 5 views at 640×360.

**Tolerance:** mean absolute difference < 0.5/255 **and** fewer than 0.5% of pixels differ by more
than 8/255.

Result: **25/25 pass.** The worst case (close-up, optimized GPU) has a mean difference of 0.0011/255,
PSNR 59 dB, and only 3 pixels out of 230,400 (0.001%) over 8/255. Those few pixels are rays that pass
right next to the photon sphere, where a rounding difference can decide whether the ray escapes or
falls in. This is why we use a tolerance instead of requiring identical images.

`compute-sanitizer --tool memcheck` reports **0 errors** for all 4 kernels
([results/profile/sanitizer.txt](results/profile/sanitizer.txt)).

## Reproducing the benchmarks

```bash
make bench     # ~3.5 min -> results/bench.csv, results/summary.md, results/plots/*.png
make profile   # profiling evidence -> results/profile/
```

Timing method:
- Headless (no window), fixed scene, same settings for every backend.
- Warm-up: 5 frames on the GPU, 1 on the CPU, not counted.
- Timed frames: 200 per GPU run, 20 for CPU 28 threads, 3 for CPU 1 thread. We report mean, median,
  95th percentile and standard deviation. The tables above use the median.
- **GPU kernel time** = `cudaEventRecord` before and after the kernel (no transfers).
  **GPU frame time** = kernel + device-to-host copy of the image (host wall clock). The upload of
  parameters is negligible (one ~100-byte struct passed as a kernel argument).
- CPU time = `std::chrono::steady_clock` around the render call.

---

## CUDA design

### Work mapping

Every pixel is one independent light ray, so we use **one thread per pixel**. A 1280×720 frame is
921,600 threads. Each thread calls the shared `trace_pixel()` and writes one 32-bit RGBA value. There
is no shared memory and no communication between threads, because the rays don't interact. The kernel
is **compute bound**: per frame it does ~77 million RK4 steps but writes only 3.7 MB.

### Baseline kernel ([src/kernel_baseline.cu](src/kernel_baseline.cu))

A direct port of the CPU loop: a 1D grid of 256-thread blocks over the row-major pixel index, so each
warp traces 32 consecutive pixels of one row. Compiled with default (IEEE-accurate) math. The image is
copied back into normal pageable memory.

### Optimizations ([src/kernel_optimized.cu](src/kernel_optimized.cu), [src/render_cuda.cu](src/render_cuda.cu))

We applied them one at a time, so the effect of each one can be measured separately (the backends
`gpu-fastmath` → `gpu-tiled` → `gpu`).

**1. Fast-math intrinsics: the main optimization, 2.1× faster.**
*Why:* the inner loop is RK4, which needs a square root and a division in each of its 4 acceleration
evaluations, plus 2 more square roots and a division for the adaptive step size. In IEEE mode, nvcc
turns each `sqrtf` and `/` into a correctly-rounded instruction sequence with a slow path for special
cases. With `--use_fast_math` they become single instructions on the special function unit (MUFU),
and `expf/logf/powf` become `__expf/__logf/__powf`. Fast-math is less accurate, so we checked the
result against the strict reference (see above): the error stays far below our tolerance.

**2. 2D warp tiles: another 3.6% (default view) to 7.4% (close-up).**
*Why:* the 32 threads of a warp run in lockstep, so a warp is as slow as its slowest ray. Rays near
the black hole need up to ~300 steps, rays to empty space ~80. With the 1D mapping a warp is a 32×1
strip of pixels. We changed it so each warp traces a compact **8×4 tile**: a 256-thread block covers
16×16 pixels, and warp *w* takes the 8×4 sub-tile at ((w mod 2)·8, (w div 2)·4). Pixels that are
close in 2D have more similar ray paths, so fewer threads sit idle waiting for the slowest ray.

**3. Pinned host memory for the copy: copy time −34%.**
*Why:* copying to pageable memory forces the driver to stage the data through a hidden pinned buffer.
Allocating the image with `cudaMallocHost` lets the GPU write straight into it with DMA: the 720p copy
goes from 0.431 to 0.286 ms. This is small next to the kernel, but it is free.

### What we tried that did not help

- **Higher occupancy.** Capping registers at 32 (`-maxrregcount=32`) raises theoretical occupancy from
  75% to 100%, but the kernel gets *slower* (8.05 → 8.28 ms). This tells us the kernel is limited by
  instruction throughput, not by memory latency, so more warps don't help
  ([results/profile/occupancy_experiment.txt](results/profile/occupancy_experiment.txt)).
- **Block shape.** In an early experiment (before the final kernels; not part of the scripts in this
  repo) we tried 256×1, 16×8 and 8×4 blocks and saw differences of only a few percent, so we focused on
  the warp-tile mapping instead.

---

## Profiling evidence

Everything is in [results/profile/](results/profile/) and can be regenerated with `make profile`.

**Profiling tools available on our machine:** Nsight Compute (`ncu`) no longer supports Pascal GPUs,
and the Nsight Systems package on our system cannot import its traces. We also tried to read
hardware counters (achieved occupancy, warp execution efficiency, IPC, ...) with `nvprof --metrics`
([scripts/profile_metrics.sh](scripts/profile_metrics.sh)). It fails with
`Internal profiling error 4211:27` both as a normal user and as root, so nvprof's counter collection
does not work with our GTX 1050 + driver 580 setup (the error logs are kept in
`results/profile/nvprof_metrics_*.txt`). So we used `nvprof` timelines, the compiled machine code
(SASS), compiler reports and our own instrumentation instead.

**1. nvprof timeline** (1280×720, 22 launches each, [nvprof_*.txt](results/profile/)): the kernel is
96–98% of GPU time for every variant. Average kernel time under the profiler: baseline 17.56 ms →
fast-math 8.41 ms → tiled 7.99 ms. Device-to-host copy: 346 µs pageable → 274 µs pinned.

**2. Instruction mix of the compiled kernels** ([sass_summary.txt](results/profile/sass_summary.txt),
from `cuobjdump -sass`; static counts in the binary):

| | Baseline | Optimized (tiled) |
|---|---|---|
| Total instructions | 2618 | 1093 (−58%) |
| FP32 arithmetic (FADD/FMUL/FFMA) | 997 | 370 |
| Special function unit (MUFU) | 65 | 60 |
| Branch / reconvergence (BRA/SSY/SYNC/...) | 368 | 38 |
| Registers per thread (ptxas) | 53 | 39 |
| Theoretical occupancy | 50% | 75% |

The precise version needs about 2.4× more instructions and almost 10× more branches. Every precise
`sqrtf` or division brings its own slow-path branch. This matches the measured 2.1× speedup of the
fast-math step.

**3. SIMT efficiency** (`--warp-stats`, [warp_stats_view*.txt](results/profile/)): we count the RK4
steps of every ray and compute useful work / (32 × slowest ray per warp) for both mappings.

| View | Mean steps per ray | 1D mapping (32×1) | Tiled mapping (8×4) | Throughput baseline → fast-math → tiled |
|---|---|---|---|---|
| default | 83.1 | 96.90% | 98.91% | 4.37 → 9.10 → 9.52 G ray-steps/s |
| close-up | 103.4 | 94.70% | 98.13% | 4.08 → 8.62 → 9.23 G ray-steps/s |

The tiles recover most of the lanes lost to divergence, and the gain is bigger in the close-up view
where ray lengths vary more, which matches the timing results.

---

## How the simulation works

Each pixel shoots one ray backwards from the camera and integrates it with RK4 until it:
- falls into the **event horizon** (r < r_s) → black (the shadow),
- crosses the **accretion disk** (plane y = 0, from r = 3 to 12) → disk color is added (the disk is
  semi-transparent, so several crossings can add up),
- escapes → star background in its final direction (this produces gravitational lensing).

Units: r_s = 1. Equation of motion (equivalent to the Schwarzschild orbit equation u'' + u = 1.5u²):

```
d²x/dλ² = -1.5 · h² · x / |x|⁵        h = |x × v| is constant along the ray
```

Other details: adaptive step `Δs ≈ 0.05·r`; the camera is a static observer (directions are corrected
by √(1 − 1/r)); the disk uses a Shakura–Sunyaev temperature profile with Doppler beaming and
gravitational redshift. All physics is in one file, [src/physics.h](src/physics.h). Its functions are
marked `BH_HD` (`__host__ __device__` for nvcc), so the CPU and GPU run exactly the same code.

## Project structure

```
├── Makefile                  build, test, bench, profile targets
├── src/
│   ├── physics.h             all physics + shading, shared by CPU and GPU
│   ├── kernels.h             GPU variant list and kernel launchers
│   ├── kernel_baseline.cu    baseline kernel (IEEE math, 1D mapping)
│   ├── kernel_optimized.cu   optimized kernels (fast-math, 8x4 warp tiles)
│   ├── render_cuda.cu        CUDA host code: memory, timing, pinned buffers
│   ├── render_ref.cpp        strict-IEEE CPU reference (for --compare)
│   ├── render_cpu.cpp        CPU benchmark renderer (OpenMP)
│   ├── render.h              backend interface
│   ├── camera.h              camera + the 5 test views
│   └── main.cpp              window/input, --bench, --compare, --warp-stats
├── tests/test_physics.cpp    physics tests
├── scripts/                  bench.sh, summary.py, plot.py, profile.sh, sass_stats.py,
│                             occupancy_experiment.sh, profile_metrics.sh,
│                             report_figures.sh
├── results/                  bench.csv, summary.md, compare.txt, plots/, profile/
├── report/                   IEEE report: main.tex, references.bib, figures/, main.pdf
└── docs/                     team split and each member's write-up
```

## Limitations and future work

- The image is copied back to the CPU and uploaded to OpenGL every frame. CUDA–OpenGL interop
  would remove the copy (~0.3 ms per frame at 720p).
- Hardware counters could not be collected: `nvprof --metrics` fails on our GPU/driver even as root
  (see Profiling).
- The CPU version is plain scalar C++. Hand-written AVX2 would make the CPU comparison fairer.
- Possible further GPU work: a cheaper integrator with error control (fewer steps per ray), and
  sorting/regrouping rays by expected length to reduce divergence further.
- The star field uses a cube map, so stars are denser near the cube corners.
- Physics: only non-rotating black holes; a Kerr (rotating) black hole would be the next step.

## Credits and references

External code and resources (no external libraries other than those listed in Requirements):
- Blackbody color approximation: Tanner Helland, "How to Convert Temperature (K) to RGB" (2012).
- Integer hash `hash_u32` in `physics.h`: the "lowbias32" hash by Chris Wellons (hash-prospector).
- **AI assistance:** we used an AI coding assistant (Claude Code, Anthropic) to write code, run tests,
  and help write the documentation and the report. The team defined the project goals and what to test
  and measure, reviewed the code and results, and is responsible for all content.

References:
- O. James, E. von Tunzelmann, P. Franklin, K. S. Thorne, "Gravitational lensing by spinning black
  holes in astrophysics, and in the movie Interstellar," *Classical and Quantum Gravity*, 32, 2015.
- J.-P. Luminet, "Image of a spherical black hole with thin accretion disk," *Astronomy and
  Astrophysics*, 75, 1979.
- N. I. Shakura, R. A. Sunyaev, "Black holes in binary systems. Observational appearance,"
  *Astronomy and Astrophysics*, 24, 1973.
- NVIDIA, *CUDA C++ Programming Guide* and *CUDA C++ Best Practices Guide*.
