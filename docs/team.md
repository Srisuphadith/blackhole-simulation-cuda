# Team and Work Split

The project has three main parts, and each one is owned by one person. We assigned them by strength:
Srisuphadith is strongest in physics, so they took the physics and correctness part. Phubordin and Adisorn are
both strong in CUDA, so Phubordin took the kernels and their optimization, and Adisorn took the CUDA host
side (memory, transfers, GPU timing) together with the benchmarking that measures everyone's work. Each part also lines up with
one of the grading areas (correctness / CUDA optimization / benchmarking):

| Member | Role | Main files | Write-up |
|---|---|---|---|
| Member 1 — Srisuphadith Rattanaprasert (66070501052) | **Physics and correctness**: how light moves near a black hole, scene shading, physics tests, the strict CPU reference and the GPU-vs-reference check | `src/physics.h`, `tests/test_physics.cpp`, `src/render_ref.cpp`, `--compare` in `src/main.cpp` | [member1-66070501052-physics.md](member1-66070501052-physics.md) |
| Member 2 — Phubordin Ramsiri (66070501041) | **CUDA kernels and profiling**: baseline kernel, the two kernel optimizations (fast-math, warp tiles), build system, profiling evidence | `src/kernel_baseline.cu`, `src/kernel_optimized.cu`, `src/kernels.h`, `Makefile`, `scripts/profile.sh`, `scripts/sass_stats.py`, `scripts/occupancy_experiment.sh`, `scripts/profile_metrics.sh`, `--warp-stats` | [member2-66070501041-gpu-optimization.md](member2-66070501041-gpu-optimization.md) |
| Member 3 — Adisorn Parama (66070501060) | **CUDA host side, CPU version, app and benchmarking**: GPU memory and timing, pinned-memory optimization, OpenMP renderer, interactive window, camera and test views, benchmark harness, tables and plots | `src/render_cuda.cu`, `src/render_cpu.cpp`, `src/camera.h`, window/`--bench` in `src/main.cpp`, `scripts/bench.sh`, `scripts/summary.py`, `scripts/plot.py`, `scripts/report_figures.sh` | [member3-66070501060-cpu-app-benchmark.md](member3-66070501060-cpu-app-benchmark.md) |

## How the parts fit together

```
                   ┌────────────────────────────────┐
                   │ Member 1: physics.h            │
                   │ trace_pixel(x, y, params)      │  "what color is this pixel?"
                   └───────────────┬────────────────┘
          ┌────────────────────────┼─────────────────────────┐
          ▼                        ▼                         ▼
┌───────────────────┐  ┌────────────────────────┐  ┌──────────────────────┐
│ Member 1:         │  │ Member 2: CUDA kernels │  │ Member 3:            │
│ render_ref.cpp    │  │ baseline / fast-math / │  │ render_cpu.cpp       │
│ strict IEEE CPU   │  │ tiled / optimized      │  │ OpenMP (1 or 28 thr) │
│ = trusted answer  │  │                        │  │                      │
└─────────┬─────────┘  └───────────┬────────────┘  └──────────┬───────────┘
          │                        │                          │
          ▼                        ▼                          ▼
   Member 1: --compare      Member 2: make profile     Member 3: make bench,
   (is every GPU image      (WHY is it faster?)        window + Tab switch
    correct?)                                          (HOW MUCH faster?)
```

- **One shared physics file.** Member 1's `trace_pixel()` is the only code that knows any physics.
  The GPU kernels, the CPU renderer and the reference all call it. This makes the speed comparison
  fair, and it means a correct reference image really proves the GPU image is correct.
- **One interface for all renderers** (`src/render.h`), so the benchmark, the compare tool and the
  `Tab` key can switch renderers with one variable.
- **Three questions, three owners:** Is it correct? (Member 1) Why is it faster? (Member 2) How much
  faster? (Member 3)

## Main results (1280×720, default view)

| Version | Frame time | FPS | Owner |
|---|---|---|---|
| CPU, 1 thread | ~2.2 s | 0.46 | Member 3 |
| CPU, 28 threads (OpenMP) | ~108 ms | 9.3 | Member 3 |
| GPU baseline kernel | 18.44 ms | 53.5 | Member 2 (kernel), Member 3 (host side) |
| GPU optimized kernel | 8.60 ms | 115.4 | Member 2 (kernel), Member 3 (pinned copy) |

- Optimized vs. baseline GPU: **2.14×** (2.08–2.32× over 5 image sizes)
- Optimized GPU vs. CPU: **250×** vs. 1 thread, **12.5×** vs. 28 threads
- Correctness: all 4 GPU versions match the strict CPU reference on all 5 views (25/25 pass)

## Technical report

The report ([report/main.pdf](../report/main.pdf)) follows the same split: Srisuphadith is responsible for
Background and the correctness parts, Phubordin for the kernel design and the profiling analysis, and
Adisorn for the host-side optimization, timing method and benchmark results. The report was drafted
with AI assistance (see the Acknowledgment), and each member reviewed the sections about their part.

## Who presents what (suggested)

| Part of the presentation | Speaker |
|---|---|
| Problem, physics, why it fits a GPU, correctness checks | Member 1 — Srisuphadith |
| Baseline kernel, fast-math and warp tiles and why they work, profiling evidence | Member 2 — Phubordin |
| Pinned memory, timing method, live demo (`Tab` to switch versions), benchmark plots | Member 3 — Adisorn |
