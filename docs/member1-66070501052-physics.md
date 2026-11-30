# Member 1 — Physics and Correctness

**Name:** Srisuphadith Rattanaprasert (66070501052)
**My files:** [src/physics.h](../src/physics.h), [tests/test_physics.cpp](../tests/test_physics.cpp),
[src/render_ref.cpp](../src/render_ref.cpp), and `run_compare()` in [src/main.cpp](../src/main.cpp)

> **How this part was made:** the code and this write-up were developed with an AI coding assistant
> (see *AI assistance* in the [README](../README.md#credits-and-references)). My role was to decide what
> this part should do, review the code and the results, and be able to explain it.

## My part in one sentence

I was responsible for the function that answers *"what color should this pixel be?"* by following a light ray
through the curved space around a black hole, and for proving it is correct: first against general
relativity, and then by checking that every GPU version gives the same image as a trusted reference.

---

## 1. The basic idea: ray tracing backwards

In real life, light goes from a light source into the camera. Simulating that is wasteful, because
almost none of it reaches the camera. So we do it **backwards**: for every pixel we shoot one ray *out
of* the camera and ask where it came from.

Near a black hole, light doesn't travel in straight lines. So each ray moves forward in many small
steps and is bent a little at each step. Each ray ends in one of three ways (`trace_ray()` in
physics.h):

| What happens to the ray | Color of the pixel |
|---|---|
| It falls into the black hole (r < 1) | Black. This makes the "shadow". |
| It crosses the accretion disk (the flat ring of hot gas) | Disk color. The disk is partly see-through, so one ray can collect color from several crossings. |
| It escapes far away | Star background color from the direction it finally travels in |

**Gravitational lensing comes out automatically.** There is no code that says "draw the back of the disk above the
black hole". The rays bend over the top by themselves.

## 2. The equation of motion

We use units where the event horizon radius r_s = 1, so the important distances are simple numbers:

| r | What is there |
|---|---|
| 1 | Event horizon: nothing comes back from inside |
| 1.5 | Photon sphere: light can orbit in a circle here |
| 3 | ISCO: innermost stable orbit, where the disk starts |

Light in Schwarzschild spacetime follows `u'' + u = 1.5 u²` (u = 1/r). Spherical coordinates are
awkward on a GPU, so the code uses an equivalent form in plain x, y, z (`geodesic_accel()`):

```
acceleration = -1.5 · h² · x / |x|⁵        h = |x × v|
```

It looks like Newtonian gravity with an extra 1/r⁵ term that only matters close to the black hole.
`h` (the ray's angular momentum) never changes, so it is computed once per ray.

- **RK4 integrator** (`rk4_step()`): instead of only using the acceleration at the current point
  (Euler's method, which drifts), RK4 samples it at 4 points per step and averages them. It is much
  more accurate for the same number of steps.
- **Adaptive step size** (`step_size()`): `step ≈ 0.05 × r`, so big steps far away and small steps
  near the black hole. This makes the renderer fast without losing accuracy.
- **Static observer camera** (`static_to_coord_dir()`): in curved space, the angle a hovering camera
  sees is not the same as the coordinate angle. Radial directions are squeezed by √(1 − 1/r). Without
  this correction the shadow came out about 2.5% too small at distance 20.

## 3. Coloring the scene

- **Accretion disk** (`shade_disk()`): temperature from the Shakura–Sunyaev thin-disk model,
  `T ∝ r^(-3/4)(1 − √(3/r))^(1/4)`, turned into a blackbody color. **Doppler beaming**: the side
  spinning toward the camera is brighter and bluer (orbital speed `β = √(0.5/(r − 1))`, which is half
  the speed of light at the inner edge). **Gravitational redshift** √(1 − 1/r) dims light from deep in
  the gravity well. Some rotating noise gives it texture.
- **Stars** (`sky_color()`): the sky is split into the 6 faces of a cube. Each face is a 220×220 grid
  and about 6% of the cells get a star. A hash function places the stars, so they are always in the
  same place on both CPU and GPU.

### Why every function starts with `BH_HD`

`BH_HD` becomes `static __host__ __device__ inline` under nvcc and `static inline` under g++. So the
**same physics code** runs on the GPU and the CPU. The `static` part matters: our files compile this
header with different math settings (strict for the reference, fast-math for the benchmarks). With
plain `inline`, the linker would keep only *one* copy for the whole program, and the "strict"
reference could silently end up using the fast-math code.

---

## 4. Proof 1: the physics matches general relativity

A picture that "looks like Interstellar" is not proof. The tests compare the simulation with known
answers from general relativity ([tests/test_physics.cpp](../tests/test_physics.cpp), run with
`make test`):

| Test | What it checks | Expected | Got |
|---|---|---|---|
| Critical impact parameter | The exact distance where a passing ray stops escaping. Theory: 3√3/2 | 2.59808 | 2.59807 |
| Light bending (b = 4 … 100) | Bending angle vs. the exact integral (computed in double precision) | b=10: 0.236136 rad | 0.236136 rad |
| Einstein's weak-field limit | Far away, bending = 2r_s/b (the 1919 eclipse result) | 0.002000 rad | 0.002003 rad |
| Photon sphere | A ray sent sideways at r = 1.5 circles the black hole | drift 0 | 5.7e-6 |
| Conservation of h | Angular momentum stays constant | drift 0 | 9.7e-7 |
| Shadow size | How big the shadow looks from distance 20 and 6 | 0.126955 / 0.406378 rad | same to 6 decimals |
| Step size | Render step (0.05) vs. a 10× smaller step | — | 3.5e-4 rad |
| Camera | Basis is orthonormal, `W` moves forward, can't enter the horizon | — | pass |

**A lesson from testing:** the first version of the bending test used a textbook series formula and was
0.46% off at b = 10. It looked like an integrator bug. When we computed the exact integral, the
simulation matched it to 6 decimals. The *series* was the inaccurate part. Lesson: make sure the
reference answer is right before blaming the code.

## 5. Proof 2: every GPU version gives the right image

The grading asks for GPU output to be "checked against a trusted reference … with a stated
tolerance". This is how it is set up.

**The trusted reference** ([src/render_ref.cpp](../src/render_ref.cpp)) is the same `physics.h`,
compiled for the CPU with **strict IEEE float math**: `-fno-fast-math -ffp-contract=off` (no
approximations, no fused multiply-add). Since Proof 1 shows this physics is correct, an image made by
this code is a trustworthy answer.

**The check** (`./build/blackhole --compare`, part of `make test`) renders 5 camera views
(default, close-up, edge-on, top-down, far) with the reference and with all 4 GPU versions plus the
CPU benchmark version, and compares every pixel.

**Tolerance:** mean absolute difference < 0.5/255 **and** fewer than 0.5% of pixels differ by more
than 8/255. Why not require identical images? Fast-math rounds slightly differently, and rays that
pass right next to the photon sphere are *chaotic*: a difference in the last bit can decide whether
the ray escapes or falls in. So a handful of pixels can legitimately change, but never many.

**Result (640×360): 25 out of 25 pass.**

| View | Optimized GPU: mean diff | max diff | pixels > 8/255 | PSNR |
|---|---|---|---|---|
| default | 0.0004/255 | 4 | 0 | 82.1 dB |
| close-up | 0.0011/255 | 135 | 3 (0.001%) | 59.1 dB |
| edge-on | 0.0005/255 | 29 | 1 | 71.9 dB |
| top-down | 0.0003/255 | 5 | 0 | 82.0 dB |
| far | 0.0004/255 | 3 | 0 | 81.8 dB |

The full table is in [results/compare.txt](../results/compare.txt). The tool also writes the GPU
image, the reference and a ×16 amplified difference image for every view (`results/compare/`). The
difference images are almost completely black. We traced the rays of all 4 pixels (in all views) that differ by more than 8/255:
every one passes very close to the photon sphere (closest approach r = 1.51–1.62) with an impact
parameter within 0.8% of the critical value, so they are exactly the chaotic rays we expected.

---

## 6. How my part connects to the others

- Member 2's kernels and Member 3's CPU renderer only call one function from my file:
  `trace_pixel(x, y, params)`. They don't need to understand the physics.
- Member 2's optimizations change how the math is done (fast-math). My `--compare` check is what
  shows that this speedup doesn't break the image.
- Member 3's camera views are the test inputs for my compare check, and the camera is tested in my
  test file.

## What I learned

- How general relativity bends light, and that the equations can be rewritten in a simple x, y, z form.
- Why RK4 and adaptive steps matter for accuracy and speed.
- How to build a chain of trust: exact physics → tested reference → GPU output within a tolerance.
- A linker detail: `inline` functions compiled with different flags can be silently merged.
