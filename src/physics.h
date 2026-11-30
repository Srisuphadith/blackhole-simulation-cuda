// physics.h — single source of truth for the black-hole renderer.
// Every function here is compiled for BOTH the CPU (g++) and the GPU (nvcc),
// so all backends produce the same image.
//
// Units: Schwarzschild radius r_s = 1  (so M = 0.5, G = c = 1)
//   event horizon  r = 1
//   photon sphere  r = 1.5
//   ISCO           r = 3
//   critical impact parameter (shadow edge) b_c = 3*sqrt(3)/2 ≈ 2.598
//
// Null geodesics are integrated in Cartesian form:
//   d²x/dλ² = -1.5 · h² · x / |x|⁵ ,   h = |x × dx/dλ|  (conserved)
// This reproduces the Schwarzschild orbit equation u'' + u = 1.5 u²  (u = 1/r).
#pragma once
#include <math.h>
#include <stdint.h>

// `static` gives every translation unit its own private copy. This matters because physics.h is
// compiled with different math flags (strict IEEE reference vs -ffast-math / --use_fast_math);
// with plain `inline` the linker would keep only ONE copy for the whole program.
#ifdef __CUDACC__
#define BH_HD static __host__ __device__ inline
#else
#define BH_HD static inline
#endif

// ---------------------------------------------------------------- vectors
struct V3 { float x, y, z; };

BH_HD V3 v3(float x, float y, float z) { V3 r = {x, y, z}; return r; }
BH_HD V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
BH_HD V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
BH_HD V3 operator-(V3 a) { return v3(-a.x, -a.y, -a.z); }
BH_HD V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
BH_HD V3 operator*(float s, V3 a) { return v3(a.x * s, a.y * s, a.z * s); }
BH_HD V3 mul(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
BH_HD float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
BH_HD V3 cross(V3 a, V3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
BH_HD float length(V3 a) { return sqrtf(dot(a, a)); }
BH_HD V3 normalize(V3 a) { return a * (1.0f / sqrtf(dot(a, a))); }
BH_HD float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
BH_HD float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// ---------------------------------------------------------------- params
struct RenderParams {
    int width, height;
    V3 cam_pos, cam_fwd, cam_right, cam_up;  // orthonormal camera basis
    float tan_half_fov;
    int max_steps;
    float step_scale;   // affine step ≈ step_scale * r / |v|
    float r_escape;     // ray is "at infinity" beyond this radius (moving outward)
    int disk_enabled;
    float disk_inner, disk_outer;
    float time;         // disk rotation (seconds)
    float exposure;
};

BH_HD RenderParams default_params(int w, int h) {
    RenderParams p;
    p.width = w; p.height = h;
    p.cam_pos = v3(0, 0, 20);
    p.cam_fwd = v3(0, 0, -1); p.cam_right = v3(1, 0, 0); p.cam_up = v3(0, 1, 0);
    p.tan_half_fov = tanf(0.5f * 60.0f * 3.14159265f / 180.0f);
    p.max_steps = 400;
    p.step_scale = 0.05f;
    p.r_escape = 60.0f;
    p.disk_enabled = 1;
    p.disk_inner = 3.0f;   // ISCO
    p.disk_outer = 12.0f;
    p.time = 0.0f;
    p.exposure = 1.6f;
    return p;
}

// ---------------------------------------------------------------- geodesic
BH_HD V3 geodesic_accel(V3 p, float h2) {
    float r2 = dot(p, p);
    float r = sqrtf(r2);
    return p * (-1.5f * h2 / (r2 * r2 * r));
}

// one classic RK4 step of (x, v) with affine step dt
BH_HD void rk4_step(V3& x, V3& v, float h2, float dt) {
    V3 k1x = v,                    k1v = geodesic_accel(x, h2);
    V3 k2x = v + k1v * (0.5f * dt), k2v = geodesic_accel(x + k1x * (0.5f * dt), h2);
    V3 k3x = v + k2v * (0.5f * dt), k3v = geodesic_accel(x + k2x * (0.5f * dt), h2);
    V3 k4x = v + k3v * dt,          k4v = geodesic_accel(x + k3x * dt, h2);
    float s = dt / 6.0f;
    x = x + (k1x + 2.0f * k2x + 2.0f * k3x + k4x) * s;
    v = v + (k1v + 2.0f * k2v + 2.0f * k3v + k4v) * s;
}

// adaptive step: spatial step ≈ step_scale * r
BH_HD float step_size(V3 x, V3 v, float step_scale) {
    return step_scale * length(x) / length(v);
}

// A static observer at position `pos` measures direction `dir_static`.
// Convert it to the coordinate (Euclidean) direction used by the integrator:
// tan(psi_coord) = tan(psi_static) / sqrt(1 - 1/r)  ->  shrink the radial part.
BH_HD V3 static_to_coord_dir(V3 pos, V3 dir_static) {
    float r = length(pos);
    V3 rhat = pos * (1.0f / r);
    float f = 1.0f - 1.0f / r;
    float s = sqrtf(f > 1e-4f ? f : 1e-4f);
    float c = dot(dir_static, rhat);
    return normalize(dir_static + rhat * (c * (s - 1.0f)));
}

// ---------------------------------------------------------------- noise / color
BH_HD uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
BH_HD float hash01(uint32_t a, uint32_t b, uint32_t c) {
    return (float)(hash_u32(a * 73856093U ^ hash_u32(b * 19349663U ^ hash_u32(c * 83492791U))) >> 8)
           * (1.0f / 16777216.0f);
}

// 2D value noise, periodic in x with period `px` (for the disk angle)
BH_HD float value_noise(float x, float y, int px, uint32_t seed) {
    float fx = floorf(x), fy = floorf(y);
    int ix = (int)fx, iy = (int)fy;
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    int ix0 = ((ix % px) + px) % px, ix1 = (ix0 + 1) % px;
    float a = hash01((uint32_t)ix0, (uint32_t)iy, seed);
    float b = hash01((uint32_t)ix1, (uint32_t)iy, seed);
    float c = hash01((uint32_t)ix0, (uint32_t)(iy + 1), seed);
    float d = hash01((uint32_t)ix1, (uint32_t)(iy + 1), seed);
    return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty;
}

// blackbody-ish RGB for temperature in Kelvin (Tanner Helland fit), 0..1
BH_HD V3 blackbody(float kelvin) {
    float t = clampf(kelvin, 1000.0f, 40000.0f) / 100.0f;
    float r, g, b;
    if (t <= 66.0f) {
        r = 255.0f;
        g = 99.4708025861f * logf(t) - 161.1195681661f;
    } else {
        r = 329.698727446f * powf(t - 60.0f, -0.1332047592f);
        g = 288.1221695283f * powf(t - 60.0f, -0.0755148492f);
    }
    if (t >= 66.0f) b = 255.0f;
    else if (t <= 19.0f) b = 0.0f;
    else b = 138.5177312231f * logf(t - 10.0f) - 305.0447927307f;
    return v3(clampf(r, 0, 255), clampf(g, 0, 255), clampf(b, 0, 255)) * (1.0f / 255.0f);
}

// ---------------------------------------------------------------- scene
// Emission + opacity of the thin accretion disk (plane y = 0) at `hit`.
// `ray_v` is the integrator velocity there (light travels along -ray_v toward camera).
BH_HD void shade_disk(V3 hit, V3 ray_v, const RenderParams& P, V3& emit, float& alpha) {
    float r = sqrtf(hit.x * hit.x + hit.z * hit.z);
    float rin = P.disk_inner;
    // Shakura–Sunyaev temperature profile T ∝ r^-3/4 (1 - sqrt(rin/r))^1/4, peak ~1 at r≈1.36 rin
    float prof = powf(rin / r, 0.75f) * powf(fmaxf(1.0f - sqrtf(rin / r), 0.0f), 0.25f) / 0.488f;
    float T = 3800.0f * prof;

    // orbital speed measured by a static observer: beta = sqrt(M/(r-2M)) = sqrt(0.5/(r-1))
    float beta = clampf(sqrtf(0.5f / (r - 1.0f)), 0.0f, 0.99f);
    float gamma = 1.0f / sqrtf(1.0f - beta * beta);
    V3 vdir = v3(-hit.z / r, 0.0f, hit.x / r);          // counter-clockwise seen from +y
    V3 n = -normalize(ray_v);                            // photon direction toward camera
    float doppler = 1.0f / (gamma * (1.0f - beta * dot(vdir, n)));
    float g = doppler * sqrtf(1.0f - 1.0f / r);          // + gravitational redshift
    float intensity = g * g * g;                         // beaming (I/ν³ invariant, ~g^3 visual)

    // turbulent texture that rotates with the Keplerian angular velocity
    float omega = sqrtf(0.5f / (r * r * r));
    float phi = atan2f(hit.z, hit.x) - omega * P.time * 4.0f;
    float a = phi * (1.0f / 6.2831853f);
    a -= floorf(a);
    float lr = logf(r) * 6.0f;
    float n1 = value_noise(a * 64.0f, lr * 1.0f, 64, 1u);
    float n2 = value_noise(a * 128.0f, lr * 2.3f, 128, 2u);
    float tex = 0.45f + 0.4f * n1 + 0.25f * n2;

    float edge = smoothstepf(rin, rin + 0.6f, r) * (1.0f - smoothstepf(P.disk_outer - 4.0f, P.disk_outer, r));
    emit = blackbody(T * g) * (intensity * prof * tex * 1.1f);
    alpha = clampf(0.95f * edge * (0.55f + 0.45f * tex), 0.0f, 1.0f);
}

// Star field + faint galactic band, looked up by the final (asymptotic) direction.
BH_HD V3 sky_color(V3 d) {
    // cube-map style cell lookup so stars are not squashed at the poles
    float ax = fabsf(d.x), ay = fabsf(d.y), az = fabsf(d.z);
    uint32_t face; float u, v, m;
    if (ax >= ay && ax >= az) { face = d.x > 0 ? 0u : 1u; m = ax; u = d.y; v = d.z; }
    else if (ay >= az)        { face = d.y > 0 ? 2u : 3u; m = ay; u = d.x; v = d.z; }
    else                      { face = d.z > 0 ? 4u : 5u; m = az; u = d.x; v = d.y; }
    const float cells = 220.0f;
    float cu = (u / m * 0.5f + 0.5f) * cells, cv = (v / m * 0.5f + 0.5f) * cells;
    float fu = floorf(cu), fv = floorf(cv);
    uint32_t iu = (uint32_t)fu, iv = (uint32_t)fv;
    V3 col = v3(0, 0, 0);
    float h = hash01(iu, iv, face + 11u);
    if (h < 0.06f) {
        float jx = hash01(iu, iv, face + 31u), jy = hash01(iu, iv, face + 47u);
        float dx = cu - fu - (0.2f + 0.6f * jx), dy = cv - fv - (0.2f + 0.6f * jy);
        float bright = (h / 0.06f);
        bright = bright * bright * bright * 5.0f + 0.15f;
        float s = expf(-(dx * dx + dy * dy) * 40.0f) * bright;
        float tint = hash01(iu, iv, face + 71u);
        col = blackbody(3500.0f + 9000.0f * tint) * s;
    }
    // galactic band around a tilted great circle
    V3 bn = normalize(v3(0.25f, 1.0f, 0.35f));
    float band = expf(-dot(d, bn) * dot(d, bn) * 18.0f);
    col = col + v3(0.10f, 0.08f, 0.13f) * (band * 0.12f) + v3(0.001f, 0.0015f, 0.003f);
    return col;
}

// ---------------------------------------------------------------- tracing
enum RayFate { RAY_CAPTURED = 0, RAY_ESCAPED = 1, RAY_MAXSTEPS = 2 };

struct RayResult {
    int fate;
    int steps;
    V3 pos, vel;     // final state
    V3 color;        // accumulated disk emission (premultiplied)
    float alpha;     // accumulated disk opacity
};

BH_HD RayResult trace_ray(V3 x, V3 dir, const RenderParams& P) {
    RayResult R;
    R.fate = RAY_MAXSTEPS;
    R.color = v3(0, 0, 0);
    R.alpha = 0.0f;
    V3 v = dir;
    V3 hv = cross(x, v);
    float h2 = dot(hv, hv);
    int i = 0;
    for (; i < P.max_steps; ++i) {
        float r = length(x);
        if (r < 1.0f) { R.fate = RAY_CAPTURED; break; }
        if (r > P.r_escape && dot(x, v) > 0.0f) { R.fate = RAY_ESCAPED; break; }

        V3 x0 = x;
        float dt = step_size(x, v, P.step_scale);
        rk4_step(x, v, h2, dt);

        // crossed the disk plane y = 0 ?
        if (P.disk_enabled && ((x0.y > 0.0f) != (x.y > 0.0f))) {
            float t = x0.y / (x0.y - x.y);
            V3 hit = x0 + (x - x0) * t;
            float rh = sqrtf(hit.x * hit.x + hit.z * hit.z);
            if (rh >= P.disk_inner && rh <= P.disk_outer) {
                V3 e; float a;
                shade_disk(hit, v, P, e, a);
                R.color = R.color + e * ((1.0f - R.alpha) * a);
                R.alpha = R.alpha + (1.0f - R.alpha) * a;
                if (R.alpha > 0.995f) { R.fate = RAY_CAPTURED; ++i; break; }  // opaque: stop
            }
        }
    }
    R.steps = i;
    R.pos = x;
    R.vel = v;
    return R;
}

// direction of the camera ray through pixel (px, py) — row 0 is the TOP row
BH_HD V3 camera_ray_dir(float px, float py, const RenderParams& P) {
    float aspect = (float)P.width / (float)P.height;
    float u = ((px + 0.5f) / (float)P.width * 2.0f - 1.0f) * P.tan_half_fov * aspect;
    float w = (1.0f - (py + 0.5f) / (float)P.height * 2.0f) * P.tan_half_fov;
    V3 d = normalize(P.cam_fwd + P.cam_right * u + P.cam_up * w);
    return static_to_coord_dir(P.cam_pos, d);
}

BH_HD uint32_t pack_rgba(V3 c) {
    uint32_t r = (uint32_t)(clampf(c.x, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint32_t g = (uint32_t)(clampf(c.y, 0.0f, 1.0f) * 255.0f + 0.5f);
    uint32_t b = (uint32_t)(clampf(c.z, 0.0f, 1.0f) * 255.0f + 0.5f);
    return r | (g << 8) | (b << 16) | 0xFF000000u;
}

BH_HD uint32_t trace_pixel(int px, int py, const RenderParams& P) {
    V3 dir = camera_ray_dir((float)px, (float)py, P);
    RayResult R = trace_ray(P.cam_pos, dir, P);
    V3 col = R.color;
    if (R.fate == RAY_ESCAPED) col = col + sky_color(normalize(R.vel)) * (1.0f - R.alpha);
    // filmic-ish tone map + gamma
    col = v3(1.0f - expf(-col.x * P.exposure), 1.0f - expf(-col.y * P.exposure),
             1.0f - expf(-col.z * P.exposure));
    col = v3(powf(col.x, 1.0f / 2.2f), powf(col.y, 1.0f / 2.2f), powf(col.z, 1.0f / 2.2f));
    return pack_rgba(col);
}
