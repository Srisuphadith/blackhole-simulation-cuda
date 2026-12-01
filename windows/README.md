# Windows demo build

This folder builds the black hole renderer as a native Windows program, so it can be shown
live on a Windows laptop. **It is only for demos.** It is not part of the course submission. All
the numbers in the main README, the docs and the report come from the Ubuntu build.

## Requirements

- NVIDIA GPU with a recent driver (tested: GTX 1050, driver 582.78)
- CUDA Toolkit 12.x (tested: 12.9). The installer sets `CUDA_PATH`
- **Visual Studio 2022** C++ build tools (tested: MSVC 14.44). The VS 2026 compiler (MSVC 14.5x) is
  newer than CUDA 12.9 supports, so `build.bat` picks the VS 2022 compiler on purpose
- Nothing else. GLFW, cmake and make are not needed

## Build and run

From `cmd` or PowerShell:

```bat
windows\build.bat
windows\build\blackhole.exe
```

You can double-click `build.bat` too. Controls are the same as on Linux: WASD to move, Q/E for
down/up, Shift to move faster, drag with the mouse or use the arrow keys to look around, Tab to
switch backend, 1/2/3 for quality, R to reset the camera, Space to pause, Esc to quit.

The other modes work too:

```bat
cd windows
build\blackhole.exe --compare --res 640x360      :: correctness check, 5 views
build\blackhole.exe --bench --backend gpu        :: quick benchmark
build\blackhole.exe --screenshot shot.ppm
```

## What was changed for Windows

Only two files are new. Everything else is compiled straight from `../src` and was **not
modified**: `physics.h`, `camera.h`, both CUDA kernels, `render_cuda.cu`, `render_cpu.cpp` and
`render_ref.cpp`. So the Windows build renders exactly the same physics as the Linux build.

| Linux (`src/main.cpp`, `Makefile`) | Windows (`main_win32.cpp`, `build.bat`) |
|---|---|
| X11 window + GLX OpenGL context | Win32 window (`CreateWindow`) + WGL context (`wglCreateContext`) |
| `XNextEvent` loop, `XLookupKeysym` | `PeekMessage` loop + `WndProc` with virtual-key codes |
| vsync off with `glXSwapIntervalEXT` | `wglSwapIntervalEXT` |
| `XStoreName` for the FPS title | `SetWindowText` |
| CPU name from `/proc/cpuinfo` | CPUID brand string (`__cpuid`) |
| `system("mkdir -p ...")` | `std::filesystem::create_directories` |
| `g++-13` host compiler | MSVC `cl.exe` (VS 2022) as both host compiler and C++ compiler |

Other details:

- `GL_CLAMP_TO_EDGE` is defined by hand, because Windows' `gl.h` only covers OpenGL 1.1.
- `SetProcessDPIAware()` stops Windows from stretching the window on high-DPI screens, so the
  resolution in the title bar is the real number of rendered pixels.
- One-shot keys (Tab, 1-3, R, Space) skip key auto-repeat. On Linux,
  `XkbSetDetectableAutoRepeat` did this job.

### Compiler flags

`build.bat` keeps the same split as the Linux Makefile, so `--compare` still means the same thing:

| Part | Linux (g++ / nvcc) | Windows (cl / nvcc) |
|---|---|---|
| CPU renderer, `main` | `-O3 -march=native -ffast-math -fopenmp` | `/O2 /arch:AVX2 /fp:fast /openmp` |
| Strict reference | `-O2 -fno-fast-math -ffp-contract=off` | `/O2 /fp:strict` (IEEE, no FMA contraction) |
| Baseline kernel | `-O3 -arch=sm_61` | same |
| Optimized kernels | `+ --use_fast_math` | same |
| Link | `-lcudart -lX11 -lGL` | `cudart_static.lib opengl32.lib user32.lib gdi32.lib` |

MSVC only supports OpenMP 2.0. The `#pragma omp parallel for schedule(dynamic, 4)` loops in `src/`
still compile, because they use a signed `int` loop variable.

## Checked on this laptop

- `build.bat` builds with no warnings. Register counts match Linux: baseline 51, fast-math 1D 40,
  tiled 39.
- `--compare --res 640x360` gives **ALL PASS** on all 5 views for all 4 GPU variants and cpu-mt.
- The interactive window opens and runs.

The scripts in `../scripts` (`bench.sh`, `profile.sh`) are not ported. They need bash, Python and
nvprof, and the official numbers come from Ubuntu anyway. Timings on Windows are a bit different
because the GPU runs under the WDDM driver model and the CPU is different. Do not put them in the
report.
