// test_physics.cpp — checks the integrator against known Schwarzschild results.
// Uses exactly the same physics.h code as the renderer.
#include <cmath>
#include <cstdio>
#include "../src/camera.h"
#include "../src/physics.h"

static int g_fail = 0;
static void check(bool ok, const char* name, const char* fmt, double got, double want, double tol) {
    printf("[%s] %-38s ", ok ? "PASS" : "FAIL", name);
    printf(fmt, got, want, tol);
    printf("\n");
    if (!ok) ++g_fail;
}

static RenderParams physics_params() {
    RenderParams p = default_params(1, 1);
    p.disk_enabled = 0;
    p.max_steps = 20000;
    p.step_scale = 0.02f;
    return p;
}

// ray coming from far away along +x with impact parameter b
static RayResult shoot(double b, double R, RenderParams p) {
    p.r_escape = (float)R;
    return trace_ray(v3((float)-R, (float)b, 0.0f), v3(1, 0, 0), p);
}

// 1) critical impact parameter b_c = 3√3/2 r_s
static void test_critical_impact() {
    RenderParams p = physics_params();
    double lo = 2.0, hi = 3.5;
    for (int i = 0; i < 40; ++i) {
        double mid = 0.5 * (lo + hi);
        RayResult r = shoot(mid, 1000.0, p);
        if (r.fate == RAY_ESCAPED) hi = mid; else lo = mid;
    }
    double bc = 0.5 * (lo + hi), want = 1.5 * std::sqrt(3.0);
    double rel = std::fabs(bc - want) / want;
    check(rel < 2e-3, "critical impact parameter b_c", "got %.5f want %.5f (rel tol %.0e)", bc, want, 2e-3);
}

// exact Schwarzschild deflection (r_s = 1):  α = 2 ∫₀^{u0} du / sqrt(1/b² - u² + u³) - π
// u0 = turning point (smallest positive root). Substitution u = u0(1 - t²) removes the
// endpoint singularity; midpoint rule in double precision.
static double exact_deflection(double b) {
    double u = 1.0 / b;  // Newton on F(u) = u³ - u² + 1/b²
    for (int i = 0; i < 100; ++i) u -= (u * u * u - u * u + 1 / (b * b)) / (3 * u * u - 2 * u);
    const int N = 2000000;
    double sum = 0;
    for (int i = 0; i < N; ++i) {
        double t = (i + 0.5) / N, uu = u * (1 - t * t);
        sum += 2 * u * t / std::sqrt(1 / (b * b) - uu * uu + uu * uu * uu);
    }
    return 2 * sum / N - 3.14159265358979323846;
}

// 2) light deflection vs the exact integral (and the weak-field limit 2 r_s / b)
static void test_deflection() {
    RenderParams p = physics_params();
    const double bs[] = {4.0, 10.0, 20.0, 50.0, 100.0};
    for (double b : bs) {
        double R = 2.0e4;
        RayResult r = shoot(b, R, p);
        V3 d = normalize(r.vel);
        double alpha = std::atan2(-(double)d.y, (double)d.x);  // bent toward the hole (-y)
        double want = exact_deflection(b);
        double rel = std::fabs(alpha - want) / want;
        char name[64];
        snprintf(name, sizeof name, "deflection angle b=%g", b);
        check(r.fate == RAY_ESCAPED && rel < 1e-3, name, "got %.6f want %.6f rad (rel tol %.0e)", alpha,
              want, 1e-3);
    }
    // Einstein's weak-field result 2 r_s / b (=4GM/c²b) for large b
    RayResult r = shoot(1000.0, 2.0e5, p);
    V3 d = normalize(r.vel);
    double alpha = std::atan2(-(double)d.y, (double)d.x);
    check(std::fabs(alpha / 2e-3 - 1) < 5e-3, "weak-field limit 2r_s/b (b=1000)",
          "got %.6f want %.6f rad (rel tol %.0e)", alpha, 2e-3, 5e-3);
}

// 3) photon sphere: a tangential ray at r = 1.5 orbits (unstable) — must stay near 1.5 for half an orbit
static void test_photon_sphere() {
    V3 x = v3(1.5f, 0, 0), v = v3(0, 0, 1);
    V3 hv = cross(x, v);
    float h2 = dot(hv, hv);
    double max_dev = 0, phi = 0;
    while (phi < 3.14159) {
        rk4_step(x, v, h2, step_size(x, v, 0.01f));
        double r = length(x);
        max_dev = std::fmax(max_dev, std::fabs(r - 1.5));
        phi = std::atan2((double)x.z, (double)x.x);
        if (phi < 0) phi += 2 * 3.14159265358979;
        if (r < 1.0 || r > 3.0) break;
    }
    check(max_dev < 1e-3, "photon sphere r=1.5 stays circular", "max |r-1.5| %.2e want %.0f tol %.0e",
          max_dev, 0.0, 1e-3);
}

// 4) h = |x × v| conserved along a strongly bent ray (b = 2.7, passes near photon sphere)
static void test_h_conservation() {
    RenderParams p = physics_params();
    p.step_scale = 0.05f;  // the renderer's default step
    V3 x = v3(-50, 2.7f, 0), v = v3(1, 0, 0);
    V3 hv = cross(x, v);
    float h2 = dot(hv, hv);
    double h0 = std::sqrt(h2), maxrel = 0;
    for (int i = 0; i < 5000 && !(length(x) > 60 && dot(x, v) > 0); ++i) {
        rk4_step(x, v, h2, step_size(x, v, p.step_scale));
        double h = length(cross(x, v));
        maxrel = std::fmax(maxrel, std::fabs(h - h0) / h0);
    }
    check(maxrel < 1e-4, "angular momentum h conserved", "max rel drift %.2e want %.0f tol %.0e", maxrel,
          0.0, 1e-4);
}

// 5) shadow size seen by a static camera at distance D: sin ψ = b_c √(1-1/D) / D
static void test_shadow_angle(double D) {
    RenderParams p = physics_params();
    p.step_scale = 0.05f;
    p.max_steps = 4000;
    V3 cam = v3(0, 0, (float)D);
    double lo = 0.0, hi = 0.5;  // angle off the line of sight (rad)
    for (int i = 0; i < 40; ++i) {
        double psi = 0.5 * (lo + hi);
        V3 ds = v3((float)std::sin(psi), 0, (float)-std::cos(psi));  // static-observer direction
        V3 dc = static_to_coord_dir(cam, ds);
        RayResult r = trace_ray(cam, dc, p);
        if (r.fate == RAY_ESCAPED) hi = psi; else lo = psi;
    }
    double psi = 0.5 * (lo + hi);
    double want = std::asin(1.5 * std::sqrt(3.0) * std::sqrt(1 - 1 / D) / D);
    double rel = std::fabs(psi - want) / want;
    char name[64];
    snprintf(name, sizeof name, "shadow angular radius D=%g", D);
    check(rel < 3e-3, name, "got %.6f want %.6f rad (rel tol %.0e)", psi, want, 3e-3);
}

// 6) the default render step size is accurate enough: compare against a 10x finer step
static void test_render_step_convergence() {
    RenderParams coarse = physics_params(), fine = physics_params();
    coarse.step_scale = 0.05f; coarse.max_steps = 400; coarse.r_escape = 60;
    fine.step_scale = 0.005f; fine.r_escape = 60;
    double worst = 0;
    for (double b = 3.0; b <= 12.0; b += 0.5) {
        V3 x = v3(-40, (float)b, 0);
        RayResult a = trace_ray(x, v3(1, 0, 0), coarse), c = trace_ray(x, v3(1, 0, 0), fine);
        if (a.fate != RAY_ESCAPED || c.fate != RAY_ESCAPED) { worst = 1; break; }
        double ang = std::acos(std::fmin(1.0, (double)dot(normalize(a.vel), normalize(c.vel))));
        worst = std::fmax(worst, ang);
    }
    check(worst < 1e-3, "step 0.05 vs 0.005 final direction", "max angle %.2e rad want %.0f tol %.0e",
          worst, 0.0, 1e-3);
}

// 7) camera basis is orthonormal and WASD moves along it
static void test_camera() {
    Camera c = Camera::initial();
    c.rotate(0.7f, 0.3f);
    V3 f = c.forward(), r = c.right(), u = c.up();
    double err = std::fabs(dot(f, r)) + std::fabs(dot(f, u)) + std::fabs(dot(r, u)) +
                 std::fabs(length(f) - 1) + std::fabs(length(r) - 1) + std::fabs(length(u) - 1);
    V3 p0 = c.pos;
    c.move(1.0f, 0, 0);
    double moved = std::fabs(dot(c.pos - p0, f) - 1.0);
    Camera d = Camera::initial();
    d.pos = v3(0, 0, 1.5f);
    d.move(-5.0f, 0, 0);  // try to fly into the hole
    bool outside = length(d.pos) >= 1.299f;
    check(err < 1e-5 && moved < 1e-5 && outside, "camera orthonormal / W moves / no horizon entry",
          "err %.1e moved-err %.1e (tol %.0e)", err, moved, 1e-5);
}

int main() {
    printf("== physics tests (r_s = 1) ==\n");
    test_critical_impact();
    test_deflection();
    test_photon_sphere();
    test_h_conservation();
    test_shadow_angle(20.0);
    test_shadow_angle(6.0);
    test_render_step_convergence();
    test_camera();
    printf("%s: %d failure(s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
