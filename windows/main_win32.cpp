// main_win32.cpp — Windows port of src/main.cpp (demo only, not part of the submission).
// Same command-line modes (--bench, --compare, --warp-stats, --screenshot); the interactive
// viewer uses Win32 + WGL instead of X11 + GLX. Physics, kernels and renderers come from ../src.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <GL/gl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "camera.h"
#include "render.h"

#ifndef GL_CLAMP_TO_EDGE  // Windows gl.h is OpenGL 1.1 only
#define GL_CLAMP_TO_EDGE 0x812F
#endif

using Clock = std::chrono::steady_clock;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- backends
// 0..3 are the GPU variants (same numbering as GpuVariant), then the two CPU backends
enum Backend { BK_GPU_BASELINE = 0, BK_GPU_FASTMATH = 1, BK_GPU_TILED = 2, BK_GPU = 3,
               BK_CPU_MT = 4, BK_CPU = 5, BK_COUNT = 6 };
static bool is_gpu(int b) { return b < GPU_VARIANTS; }
static const char* backend_name(int b) {
    if (is_gpu(b)) return gpu_variant_name(b);
    return b == BK_CPU_MT ? "cpu-mt" : "cpu";
}
static int parse_backend(const char* s) {
    if (!strcmp(s, "gpu-opt")) return BK_GPU;
    for (int b = 0; b < BK_COUNT; ++b)
        if (!strcmp(s, backend_name(b))) return b;
    fprintf(stderr, "unknown backend '%s' (gpu|gpu-tiled|gpu-fastmath|gpu-baseline|cpu-mt|cpu)\n", s);
    exit(2);
}

struct FrameTime {
    double wall_ms;    // whole frame as seen by the host
    double kernel_ms;  // GPU kernel only (= wall for CPU)
    double copy_ms;    // device -> host copy (0 for CPU)
};

static FrameTime render_frame(int bk, const RenderParams& p, uint32_t* buf, int threads) {
    FrameTime ft;
    double t0 = now_ms();
    GpuTiming gt = {0, 0};
    if (is_gpu(bk)) {
        if (!gpu_render(p, buf, bk, &gt)) { fprintf(stderr, "gpu_render failed\n"); exit(1); }
    } else {
        cpu_render(p, buf, bk == BK_CPU ? 1 : threads);
    }
    ft.wall_ms = now_ms() - t0;
    ft.kernel_ms = is_gpu(bk) ? gt.kernel_ms : ft.wall_ms;
    ft.copy_ms = is_gpu(bk) ? gt.copy_ms : 0.0;
    return ft;
}

// Image buffer: pinned host memory for the optimized GPU path, normal (pageable) memory otherwise
struct ImageBuffer {
    std::vector<uint32_t> pageable;
    uint32_t* pinned = nullptr;
    size_t n = 0;
    uint32_t* data() { return pinned ? pinned : pageable.data(); }
    void alloc(size_t count, bool want_pinned) {
        release();
        n = count;
        if (want_pinned) pinned = gpu_alloc_pinned(count);
        if (!pinned) pageable.assign(count, 0);
    }
    void release() {
        if (pinned) gpu_free_pinned(pinned);
        pinned = nullptr;
        pageable.clear();
        pageable.shrink_to_fit();
    }
    ~ImageBuffer() { release(); }
};

// no /proc/cpuinfo on Windows -> read the brand string with CPUID
static std::string cpu_model() {
    int r[4];
    __cpuid(r, 0x80000000);
    if ((unsigned)r[0] < 0x80000004u) return "unknown CPU";
    char brand[49] = {0};
    for (int i = 0; i < 3; ++i) {
        __cpuid(r, 0x80000002 + i);
        memcpy(brand + 16 * i, r, 16);
    }
    std::string s = brand;
    size_t a = s.find_first_not_of(' ');
    return a == std::string::npos ? "unknown CPU" : s.substr(a);
}

static void write_ppm(const std::string& path, const uint32_t* img, int w, int h) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { perror(path.c_str()); return; }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        uint32_t c = img[i];
        unsigned char px[3] = {(unsigned char)(c & 255), (unsigned char)((c >> 8) & 255),
                               (unsigned char)((c >> 16) & 255)};
        fwrite(px, 1, 3, f);
    }
    fclose(f);
}

// ---------------------------------------------------------------- options
struct Options {
    int width = 1280, height = 720;
    int backend = BK_GPU;
    int view = 0;
    int max_steps = 400;
    int threads = 0;
    int frames = -1;
    int warmup = -1;
    bool bench = false, compare = false, warp_stats = false;
    const char* csv = nullptr;
    const char* screenshot = nullptr;
    const char* outdir = "results";
};

static void usage() {
    printf(
        "usage: blackhole [options]\n"
        "  --backend B        gpu (optimized, default) | gpu-tiled | gpu-fastmath | gpu-baseline\n"
        "                     | cpu-mt | cpu\n"
        "  --res WxH          resolution (default 1280x720)\n"
        "  --view N           camera preset 0..4: default, close-up, edge-on, top-down, far\n"
        "  --steps N          max integration steps per ray (default 400)\n"
        "  --threads N        OpenMP threads for cpu-mt (default all)\n"
        "  --bench            headless benchmark of --backend at --res / --view\n"
        "  --frames N --warmup N   benchmark frame counts\n"
        "  --csv FILE         append the benchmark row to a CSV file\n"
        "  --compare          check every GPU variant and cpu-mt against the strict CPU reference\n"
        "                     on all 5 views (or only --view N if given)\n"
        "  --warp-stats       ray steps per pixel -> SIMT efficiency of each thread mapping,\n"
        "                     and GPU throughput (ray-steps per second) of each variant\n"
        "  --screenshot F.ppm render one frame with --backend, no window\n");
}

static Options parse(int argc, char** argv, bool* view_given) {
    Options o;
    *view_given = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--backend") o.backend = parse_backend(next());
        else if (a == "--res") { if (sscanf(next(), "%dx%d", &o.width, &o.height) != 2) exit(2); }
        else if (a == "--view") { o.view = atoi(next()); *view_given = true; }
        else if (a == "--steps") o.max_steps = atoi(next());
        else if (a == "--threads") o.threads = atoi(next());
        else if (a == "--bench") o.bench = true;
        else if (a == "--frames") o.frames = atoi(next());
        else if (a == "--warmup") o.warmup = atoi(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--compare") o.compare = true;
        else if (a == "--warp-stats") o.warp_stats = true;
        else if (a == "--screenshot") o.screenshot = next();
        else if (a == "-h" || a == "--help") { usage(); exit(0); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); exit(2); }
    }
    if (o.view < 0 || o.view >= Camera::kNumViews) { fprintf(stderr, "--view must be 0..4\n"); exit(2); }
    return o;
}

// fixed scene for tests and benchmarks: camera preset, disk frozen at time 0
static RenderParams fixed_params(int w, int h, int view, int max_steps) {
    RenderParams p = default_params(w, h);
    p.max_steps = max_steps;
    Camera::view(view).apply(p);
    p.time = 0.0f;
    return p;
}

static void need_gpu() {
    std::string err;
    if (!gpu_init(&err)) { fprintf(stderr, "CUDA init failed: %s\n", err.c_str()); exit(1); }
}

struct Stats { double mean, median, p95, stddev; };
static Stats stats_of(std::vector<double> v) {
    Stats s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    s.median = v[v.size() / 2];
    s.p95 = v[std::min(v.size() - 1, (size_t)std::ceil(v.size() * 0.95) - 1)];
    double var = 0;
    for (double x : v) var += (x - s.mean) * (x - s.mean);
    s.stddev = std::sqrt(var / v.size());
    return s;
}

// ---------------------------------------------------------------- benchmark
static int run_bench(Options o) {
    if (is_gpu(o.backend)) need_gpu();
    int threads = o.backend == BK_CPU ? 1 : (o.threads > 0 ? o.threads : cpu_max_threads());
    if (o.frames < 0) o.frames = is_gpu(o.backend) ? 200 : (o.backend == BK_CPU_MT ? 20 : 3);
    if (o.warmup < 0) o.warmup = is_gpu(o.backend) ? 5 : 1;
    RenderParams p = fixed_params(o.width, o.height, o.view, o.max_steps);
    ImageBuffer buf;
    buf.alloc((size_t)o.width * o.height, o.backend == BK_GPU);  // only the optimized path is pinned

    for (int i = 0; i < o.warmup; ++i) render_frame(o.backend, p, buf.data(), threads);
    std::vector<double> wall, kern, copy;
    for (int i = 0; i < o.frames; ++i) {
        FrameTime ft = render_frame(o.backend, p, buf.data(), threads);
        wall.push_back(ft.wall_ms);
        kern.push_back(ft.kernel_ms);
        copy.push_back(ft.copy_ms);
    }
    Stats w = stats_of(wall), k = stats_of(kern), c = stats_of(copy);
    GpuKernelStats ks = {0, 0, 0, 0, 0.0f};
    if (is_gpu(o.backend)) gpu_kernel_stats(o.backend, &ks);
    std::string dev = is_gpu(o.backend) ? gpu_name() : cpu_model();
    int thr = is_gpu(o.backend) ? 0 : threads;

    printf("backend=%s view=%s res=%dx%d steps=%d frames=%d threads=%d device=\"%s\"\n",
           backend_name(o.backend), Camera::view_name(o.view), o.width, o.height, o.max_steps,
           o.frames, thr, dev.c_str());
    printf("  frame  mean %8.2f ms  median %8.2f  p95 %8.2f  std %6.2f  ->  %8.2f FPS\n", w.mean,
           w.median, w.p95, w.stddev, 1000.0 / w.mean);
    if (is_gpu(o.backend)) {
        printf("  kernel mean %8.2f ms  median %8.2f  p95 %8.2f  std %6.2f  ->  %8.2f FPS\n", k.mean,
               k.median, k.p95, k.stddev, 1000.0 / k.mean);
        printf("  copy   mean %8.3f ms (%s host memory)   registers %d  occupancy %.0f%% "
               "(%d blocks x %d threads per SM)\n",
               c.mean, o.backend == BK_GPU ? "pinned" : "pageable", ks.registers,
               100.0 * ks.occupancy, ks.blocks_per_sm, ks.block_threads);
    }
    if (o.csv) {
        std::ifstream test(o.csv);
        bool exists = test.good();
        test.close();
        FILE* f = fopen(o.csv, "a");
        if (!f) { perror(o.csv); return 1; }
        if (!exists)
            fprintf(f, "backend,view,width,height,max_steps,frames,threads,mean_ms,median_ms,p95_ms,"
                       "std_ms,fps,kernel_mean_ms,kernel_median_ms,kernel_std_ms,kernel_fps,"
                       "copy_mean_ms,registers,occupancy,device\n");
        fprintf(f, "%s,%s,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%.4f,%.4f,%.4f,%.3f,%.4f,%d,%.3f,\"%s\"\n",
                backend_name(o.backend), Camera::view_name(o.view), o.width, o.height, o.max_steps,
                o.frames, thr, w.mean, w.median, w.p95, w.stddev, 1000.0 / w.mean, k.mean, k.median,
                k.stddev, 1000.0 / k.mean, c.mean, ks.registers, ks.occupancy, dev.c_str());
        fclose(f);
    }
    return 0;
}

// ---------------------------------------------------------------- correctness
struct Diff { double mean; int max; double frac_bad; double psnr; };
static Diff diff_images(const uint32_t* a, const uint32_t* b, size_t n, uint32_t* vis) {
    double sum = 0, sq = 0;
    int maxd = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        int m = 0;
        for (int ch = 0; ch < 3; ++ch) {
            int d = abs((int)((a[i] >> (8 * ch)) & 255) - (int)((b[i] >> (8 * ch)) & 255));
            sum += d;
            sq += (double)d * d;
            m = std::max(m, d);
        }
        maxd = std::max(maxd, m);
        if (m > 8) ++bad;
        if (vis) {
            uint32_t v = (uint32_t)std::min(255, m * 16);
            vis[i] = v | (v << 8) | (v << 16) | 0xFF000000u;
        }
    }
    Diff d;
    d.mean = sum / (3.0 * n);
    d.max = maxd;
    d.frac_bad = (double)bad / n;
    double mse = sq / (3.0 * n);
    d.psnr = mse > 0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : 99.0;
    return d;
}

// Tolerance (stated in README): mean |diff| < 0.5/255 and < 0.5% of pixels differ by more than 8/255.
// Small differences are expected: fast-math and the CPU's FMA/vectorization round differently, and
// rays near the photon sphere are chaotic (a tiny change can flip "escape" vs "captured").
static const double kTolMean = 0.5, kTolFrac = 0.005;

static int run_compare(const Options& o, bool view_given) {
    need_gpu();
    const int cands[] = {BK_GPU_BASELINE, BK_GPU_FASTMATH, BK_GPU_TILED, BK_GPU, BK_CPU_MT};
    size_t n = (size_t)o.width * o.height;
    std::vector<uint32_t> ref(n), img(n), vis(n);
    std::string dir = std::string(o.outdir) + "/compare";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) fprintf(stderr, "cannot create %s\n", dir.c_str());
    int failures = 0;
    printf("Correctness check vs. strict-IEEE CPU reference @ %dx%d, max_steps=%d\n", o.width, o.height,
           o.max_steps);
    printf("Tolerance: mean |diff| < %.1f/255 and < %.1f%% of pixels with |diff| > 8/255\n\n", kTolMean,
           kTolFrac * 100);
    printf("%-9s %-13s %12s %9s %14s %9s  %s\n", "view", "backend", "mean|diff|", "max|diff|",
           "pixels>8", "PSNR dB", "result");
    for (int v = 0; v < Camera::kNumViews; ++v) {
        if (view_given && v != o.view) continue;
        RenderParams p = fixed_params(o.width, o.height, v, o.max_steps);
        cpu_render_reference(p, ref.data());
        write_ppm(dir + "/" + Camera::view_name(v) + "_reference.ppm", ref.data(), o.width, o.height);
        for (int b : cands) {
            render_frame(b, p, img.data(), o.threads);
            Diff d = diff_images(ref.data(), img.data(), n, vis.data());
            bool ok = d.mean < kTolMean && d.frac_bad < kTolFrac;
            if (!ok) ++failures;
            printf("%-9s %-13s %8.4f/255 %9d %8zu (%.3f%%) %9.1f  %s\n", Camera::view_name(v),
                   backend_name(b), d.mean, d.max, (size_t)(d.frac_bad * n + 0.5), d.frac_bad * 100,
                   d.psnr, ok ? "PASS" : "FAIL");
            if (b == BK_GPU) {
                write_ppm(dir + "/" + Camera::view_name(v) + "_gpu.ppm", img.data(), o.width, o.height);
                write_ppm(dir + "/" + Camera::view_name(v) + "_diff_x16.ppm", vis.data(), o.width, o.height);
            }
        }
    }
    printf("\n%s (%d failure(s)); images in %s/\n", failures ? "FAIL" : "ALL PASS", failures, dir.c_str());
    return failures ? 1 : 0;
}

// ---------------------------------------------------------------- warp statistics
// A warp runs until its slowest ray finishes. SIMT efficiency = useful steps / (32 * max steps per
// warp), summed over all warps. Computed from the per-pixel step counts for each thread mapping.
static int run_warp_stats(const Options& o) {
    need_gpu();
    RenderParams p = fixed_params(o.width, o.height, o.view, o.max_steps);
    int W = o.width, H = o.height;
    std::vector<int> steps((size_t)W * H);
    cpu_step_counts(p, steps.data());
    long long total = 0;
    int maxs = 0;
    for (int s : steps) { total += s; maxs = std::max(maxs, s); }

    // 1D mapping (baseline, gpu-fastmath): warp k = linear pixels [32k, 32k+32)
    long long work1d = 0;
    for (size_t w0 = 0; w0 < steps.size(); w0 += 32) {
        int m = 0;
        for (size_t i = w0; i < std::min(steps.size(), w0 + 32); ++i) m = std::max(m, steps[i]);
        work1d += 32LL * m;
    }
    // tiled mapping (gpu-tiled, gpu): warp = 8x4 tile
    long long work2d = 0;
    for (int ty = 0; ty < H; ty += 4)
        for (int tx = 0; tx < W; tx += 8) {
            int m = 0;
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 8; ++i)
                    if (tx + i < W && ty + j < H) m = std::max(m, steps[(size_t)(ty + j) * W + tx + i]);
            work2d += 32LL * m;
        }
    printf("Warp statistics, view=%s %dx%d max_steps=%d\n", Camera::view_name(o.view), W, H, o.max_steps);
    printf("  ray steps: total %lld, mean %.1f per pixel, max %d\n", total, (double)total / (W * H), maxs);
    printf("  SIMT efficiency, 1D mapping (32x1 warps): %.2f%%\n", 100.0 * total / work1d);
    printf("  SIMT efficiency, tiled mapping (8x4 warps): %.2f%%\n", 100.0 * total / work2d);
    printf("  GPU throughput (median kernel time of 50 frames):\n");
    std::vector<uint32_t> img((size_t)W * H);
    for (int v = 0; v < GPU_VARIANTS - 1; ++v) {  // gpu (opt) has the same kernel as gpu-tiled
        for (int i = 0; i < 5; ++i) render_frame(v, p, img.data(), 0);
        std::vector<double> k;
        for (int i = 0; i < 50; ++i) k.push_back(render_frame(v, p, img.data(), 0).kernel_ms);
        double med = stats_of(k).median;
        printf("    %-13s %7.3f ms  ->  %6.2f G ray-steps/s\n", gpu_variant_name(v), med,
               total / (med * 1e-3) / 1e9);
    }
    return 0;
}

static int run_screenshot(const Options& o) {
    if (is_gpu(o.backend)) need_gpu();
    RenderParams p = fixed_params(o.width, o.height, o.view, o.max_steps);
    std::vector<uint32_t> buf((size_t)o.width * o.height);
    FrameTime ft = render_frame(o.backend, p, buf.data(), o.threads);
    write_ppm(o.screenshot, buf.data(), o.width, o.height);
    printf("wrote %s (%s, view %s, %.1f ms)\n", o.screenshot, backend_name(o.backend),
           Camera::view_name(o.view), ft.wall_ms);
    return 0;
}

// ---------------------------------------------------------------- interactive (Win32 + WGL)
// Window messages update this state; the render loop reads it (same logic as the X11 version).
struct InputState {
    bool keys[512] = {false};
    bool running = true;
    bool dragging = false;
    int last_mx = 0, last_my = 0;
    int drag_dx = 0, drag_dy = 0;  // mouse motion accumulated since the last frame
    int win_w = 1, win_h = 1;
    int pressed[64];               // one-shot key presses (Esc, Tab, 1-3, R, Space)
    int n_pressed = 0;
};
static InputState g_in;

static int kidx(WPARAM vk) {
    switch (vk) {
        case 'W': return 'w'; case 'A': return 'a'; case 'S': return 's';
        case 'D': return 'd'; case 'Q': return 'q'; case 'E': return 'e';
        case VK_LEFT: return 256; case VK_RIGHT: return 257; case VK_UP: return 258;
        case VK_DOWN: return 259; case VK_SHIFT: return 260;
        default: return -1;
    }
}

static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
        case WM_CLOSE: g_in.running = false; return 0;
        case WM_SIZE:
            g_in.win_w = std::max(1, (int)LOWORD(lp));
            g_in.win_h = std::max(1, (int)HIWORD(lp));
            return 0;
        case WM_KILLFOCUS:
            memset(g_in.keys, 0, sizeof(g_in.keys));
            g_in.dragging = false;
            ReleaseCapture();
            return 0;
        case WM_KEYDOWN:
        case WM_SYSKEYDOWN: {
            int i = kidx(wp);
            if (i >= 0) g_in.keys[i] = true;
            bool repeat = (lp >> 30) & 1;  // ignore auto-repeat for one-shot keys
            if (!repeat && g_in.n_pressed < 64) g_in.pressed[g_in.n_pressed++] = (int)wp;
            return 0;
        }
        case WM_KEYUP:
        case WM_SYSKEYUP: {
            int i = kidx(wp);
            if (i >= 0) g_in.keys[i] = false;
            return 0;
        }
        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
            g_in.dragging = true;
            g_in.last_mx = (short)LOWORD(lp); g_in.last_my = (short)HIWORD(lp);
            SetCapture(hwnd);
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
            g_in.dragging = false;
            ReleaseCapture();
            return 0;
        case WM_MOUSEMOVE:
            if (g_in.dragging) {
                int x = (short)LOWORD(lp), y = (short)HIWORD(lp);
                g_in.drag_dx += x - g_in.last_mx;
                g_in.drag_dy += y - g_in.last_my;
                g_in.last_mx = x; g_in.last_my = y;
            }
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

typedef BOOL(WINAPI* SwapIntervalEXT)(int);

static int run_interactive(Options o) {
    SetProcessDPIAware();  // render at real pixel size instead of being stretched by DPI scaling
    HINSTANCE hinst = GetModuleHandleA(nullptr);
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = hinst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "BlackHoleWindow";
    RegisterClassA(&wc);
    // ask for a window whose client area is exactly width x height
    RECT rc = {0, 0, o.width, o.height};
    DWORD style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
    AdjustWindowRect(&rc, style, FALSE);
    HWND hwnd = CreateWindowA(wc.lpszClassName, "Black Hole", style, CW_USEDEFAULT, CW_USEDEFAULT,
                              rc.right - rc.left, rc.bottom - rc.top, nullptr, nullptr, hinst, nullptr);
    if (!hwnd) { fprintf(stderr, "CreateWindow failed\n"); return 1; }
    HDC hdc = GetDC(hwnd);
    PIXELFORMATDESCRIPTOR pfd = {};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 24;
    int pf = ChoosePixelFormat(hdc, &pfd);
    if (!pf || !SetPixelFormat(hdc, pf, &pfd)) { fprintf(stderr, "no suitable pixel format\n"); return 1; }
    HGLRC ctx = wglCreateContext(hdc);
    wglMakeCurrent(hdc, ctx);
    // disable vsync so FPS reflects render speed
    if (auto f = (SwapIntervalEXT)wglGetProcAddress("wglSwapIntervalEXT")) f(0);

    GetClientRect(hwnd, &rc);
    g_in.win_w = std::max(1, (int)(rc.right - rc.left));
    g_in.win_h = std::max(1, (int)(rc.bottom - rc.top));

    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glEnable(GL_TEXTURE_2D);

    std::string err;
    bool gpu_ok = gpu_init(&err);
    if (!gpu_ok) {
        fprintf(stderr, "CUDA unavailable (%s) -> using cpu-mt\n", err.c_str());
        if (is_gpu(o.backend)) o.backend = BK_CPU_MT;
    }
    // Tab cycles through every backend, fastest first
    const int tab_order[BK_COUNT] = {BK_GPU, BK_GPU_TILED, BK_GPU_FASTMATH, BK_GPU_BASELINE, BK_CPU_MT, BK_CPU};

    // quality presets: render scale, max steps
    const float q_scale[3] = {0.5f, 1.0f, 1.0f};
    const int q_steps[3] = {250, o.max_steps, std::max(o.max_steps, 1000)};
    int quality = 1;
    Camera cam = Camera::view(o.view);
    bool* keys = g_in.keys;
    float sim_time = 0.0f;
    bool paused = false;
    ImageBuffer buf;
    int tex_w = 0, tex_h = 0;
    double last = now_ms(), title_t = last;
    double acc_frame = 0, acc_render = 0, acc_kernel = 0;
    int acc_n = 0;

    while (g_in.running) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) g_in.running = false;
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        for (int i = 0; i < g_in.n_pressed; ++i) {
            int k = g_in.pressed[i];
            if (k == VK_ESCAPE) g_in.running = false;
            else if (k == VK_TAB) {
                int pos = 0;
                while (tab_order[pos] != o.backend) ++pos;
                do {
                    pos = (pos + 1) % BK_COUNT;
                } while (is_gpu(tab_order[pos]) && !gpu_ok);
                o.backend = tab_order[pos];
                acc_n = 0; acc_frame = acc_render = acc_kernel = 0;
            } else if (k == '1' || k == '2' || k == '3') quality = k - '1';
            else if (k == 'R') cam = Camera::view(o.view);
            else if (k == VK_SPACE) paused = !paused;
        }
        g_in.n_pressed = 0;
        if (g_in.drag_dx || g_in.drag_dy) {
            cam.rotate(g_in.drag_dx * 0.004f, -g_in.drag_dy * 0.004f);
            g_in.drag_dx = g_in.drag_dy = 0;
        }
        if (!g_in.running) break;

        double t = now_ms();
        float dt = (float)std::min(0.1, (t - last) / 1000.0);  // clamp so slow CPU frames don't teleport
        last = t;
        if (!paused) sim_time += dt;

        float speed = (keys[260] ? 15.0f : 5.0f) * dt;
        float f = (keys['w'] - keys['s']) * speed;
        float s = (keys['d'] - keys['a']) * speed;
        float u = (keys['e'] - keys['q']) * speed;
        cam.move(f, s, u);
        float rs = 1.5f * dt;
        cam.rotate((keys[257] - keys[256]) * rs, (keys[258] - keys[259]) * rs);

        int win_w = g_in.win_w, win_h = g_in.win_h;
        int rw = std::max(16, (int)(win_w * q_scale[quality]));
        int rh = std::max(16, (int)(win_h * q_scale[quality]));
        RenderParams p = default_params(rw, rh);
        p.max_steps = q_steps[quality];
        p.time = sim_time;
        cam.apply(p);
        if (buf.n != (size_t)rw * rh) buf.alloc((size_t)rw * rh, gpu_ok);

        FrameTime ft = render_frame(o.backend, p, buf.data(), o.threads);

        if (rw != tex_w || rh != tex_h) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, rw, rh, 0, GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
            tex_w = rw; tex_h = rh;
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, rw, rh, GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
        }
        glViewport(0, 0, win_w, win_h);
        glClear(GL_COLOR_BUFFER_BIT);
        glBegin(GL_QUADS);  // row 0 of the image is the top -> flip v
        glTexCoord2f(0, 1); glVertex2f(-1, -1);
        glTexCoord2f(1, 1); glVertex2f(1, -1);
        glTexCoord2f(1, 0); glVertex2f(1, 1);
        glTexCoord2f(0, 0); glVertex2f(-1, 1);
        glEnd();
        SwapBuffers(hdc);

        double frame_ms = now_ms() - t;
        acc_frame += frame_ms; acc_render += ft.wall_ms; acc_kernel += ft.kernel_ms; ++acc_n;
        if (t - title_t > 300.0 && acc_n > 0) {
            char title[256];
            float r = length(cam.pos);
            const char* qn[3] = {"low", "med", "high"};
            if (is_gpu(o.backend))
                snprintf(title, sizeof title,
                         "Black Hole | %s (%s) | %dx%d %s | %.1f FPS | kernel %.1f ms | r=%.1f",
                         backend_name(o.backend), gpu_name().c_str(), rw, rh, qn[quality],
                         1000.0 * acc_n / acc_frame, acc_kernel / acc_n, r);
            else
                snprintf(title, sizeof title,
                         "Black Hole | %s (%d thr) | %dx%d %s | %.1f FPS | render %.1f ms | r=%.1f",
                         backend_name(o.backend),
                         o.backend == BK_CPU ? 1 : (o.threads > 0 ? o.threads : cpu_max_threads()),
                         rw, rh, qn[quality], 1000.0 * acc_n / acc_frame, acc_render / acc_n, r);
            SetWindowTextA(hwnd, title);
            printf("\r%s   ", title);
            fflush(stdout);
            title_t = t;
            acc_n = 0; acc_frame = acc_render = acc_kernel = 0;
        }
    }
    printf("\n");
    buf.release();
    gpu_shutdown();
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(ctx);
    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}

int main(int argc, char** argv) {
    bool view_given;
    Options o = parse(argc, argv, &view_given);
    if (o.bench) return run_bench(o);
    if (o.compare) return run_compare(o, view_given);
    if (o.warp_stats) return run_warp_stats(o);
    if (o.screenshot) return run_screenshot(o);
    return run_interactive(o);
}
