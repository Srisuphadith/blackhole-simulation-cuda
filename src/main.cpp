// main.cpp — interactive viewer (X11 + GLX), benchmark, CPU/GPU comparison
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <X11/XKBlib.h>
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <GL/gl.h>
#include <GL/glx.h>

#include "camera.h"
#include "render.h"

using Clock = std::chrono::steady_clock;
static double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- backends
enum Backend { BK_GPU = 0, BK_CPU_MT = 1, BK_CPU = 2 };
static const char* backend_name(int b) {
    return b == BK_GPU ? "gpu" : (b == BK_CPU_MT ? "cpu-mt" : "cpu");
}
static int parse_backend(const char* s) {
    if (!strcmp(s, "gpu")) return BK_GPU;
    if (!strcmp(s, "cpu-mt")) return BK_CPU_MT;
    if (!strcmp(s, "cpu")) return BK_CPU;
    fprintf(stderr, "unknown backend '%s' (gpu|cpu-mt|cpu)\n", s);
    exit(2);
}

// returns wall ms; kernel_ms set for GPU (else = wall)
static double render_frame(int bk, const RenderParams& p, uint32_t* buf, int threads,
                           double* kernel_ms) {
    double t0 = now_ms();
    float kms = 0.0f;
    if (bk == BK_GPU) {
        if (!gpu_render(p, buf, &kms)) { fprintf(stderr, "gpu_render failed\n"); exit(1); }
    } else {
        cpu_render(p, buf, bk == BK_CPU ? 1 : threads);
    }
    double wall = now_ms() - t0;
    if (kernel_ms) *kernel_ms = bk == BK_GPU ? kms : wall;
    return wall;
}

static std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) {
            auto p = line.find(':');
            std::string s = line.substr(p + 2);
            return s;
        }
    return "unknown CPU";
}

static void write_ppm(const char* path, const std::vector<uint32_t>& img, int w, int h) {
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); return; }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (uint32_t c : img) {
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
    int max_steps = 400;
    int threads = 0;
    int frames = -1;
    int warmup = -1;
    int bx = 16, by = 8;
    bool bench = false, compare = false;
    const char* csv = nullptr;
    const char* screenshot = nullptr;
    const char* outdir = "results";
};

static void usage() {
    printf(
        "usage: blackhole [options]\n"
        "  --backend gpu|cpu-mt|cpu   renderer (default gpu)\n"
        "  --res WxH                  resolution (default 1280x720)\n"
        "  --steps N                  max integration steps per ray (default 400)\n"
        "  --threads N                OpenMP threads for cpu-mt (default all)\n"
        "  --blocksize BXxBY          CUDA block size (default 16x8)\n"
        "  --bench                    headless benchmark (fixed camera)\n"
        "  --frames N --warmup N      benchmark frame counts\n"
        "  --csv FILE                 append benchmark row to CSV\n"
        "  --compare                  render with gpu and cpu-mt, compare pixels\n"
        "  --screenshot FILE.ppm      headless render of one frame with --backend\n");
}

static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--backend") o.backend = parse_backend(next());
        else if (a == "--res") { if (sscanf(next(), "%dx%d", &o.width, &o.height) != 2) exit(2); }
        else if (a == "--steps") o.max_steps = atoi(next());
        else if (a == "--threads") o.threads = atoi(next());
        else if (a == "--blocksize") { if (sscanf(next(), "%dx%d", &o.bx, &o.by) != 2) exit(2); }
        else if (a == "--bench") o.bench = true;
        else if (a == "--frames") o.frames = atoi(next());
        else if (a == "--warmup") o.warmup = atoi(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--compare") o.compare = true;
        else if (a == "--screenshot") o.screenshot = next();
        else if (a == "-h" || a == "--help") { usage(); exit(0); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); exit(2); }
    }
    return o;
}

static RenderParams bench_params(const Options& o) {
    RenderParams p = default_params(o.width, o.height);
    p.max_steps = o.max_steps;
    Camera::initial().apply(p);
    p.time = 0.0f;
    return p;
}

static void need_gpu() {
    std::string err;
    if (!gpu_init(&err)) { fprintf(stderr, "CUDA init failed: %s\n", err.c_str()); exit(1); }
}

// ---------------------------------------------------------------- benchmark
static int run_bench(Options o) {
    if (o.backend == BK_GPU) need_gpu();
    int threads = o.backend == BK_CPU ? 1 : (o.threads > 0 ? o.threads : cpu_max_threads());
    if (o.frames < 0) o.frames = o.backend == BK_GPU ? 200 : (o.backend == BK_CPU_MT ? 20 : 3);
    if (o.warmup < 0) o.warmup = o.backend == BK_GPU ? 5 : 1;
    RenderParams p = bench_params(o);
    std::vector<uint32_t> buf((size_t)o.width * o.height);

    for (int i = 0; i < o.warmup; ++i) render_frame(o.backend, p, buf.data(), threads, nullptr);
    std::vector<double> wall, kern;
    for (int i = 0; i < o.frames; ++i) {
        double k;
        wall.push_back(render_frame(o.backend, p, buf.data(), threads, &k));
        kern.push_back(k);
    }
    auto stats = [](std::vector<double> v, double& mean, double& med, double& p95) {
        std::sort(v.begin(), v.end());
        double s = 0; for (double x : v) s += x;
        mean = s / v.size();
        med = v[v.size() / 2];
        p95 = v[std::min(v.size() - 1, (size_t)std::ceil(v.size() * 0.95) - 1)];
    };
    double wm, wmed, wp95, km, kmed, kp95;
    stats(wall, wm, wmed, wp95);
    stats(kern, km, kmed, kp95);
    std::string dev = o.backend == BK_GPU ? gpu_name() : cpu_model();
    printf("backend=%s res=%dx%d steps=%d frames=%d threads=%d device=\"%s\"\n",
           backend_name(o.backend), o.width, o.height, o.max_steps, o.frames,
           o.backend == BK_GPU ? 0 : threads, dev.c_str());
    printf("  frame  mean %.2f ms  median %.2f ms  p95 %.2f ms  ->  %.2f FPS\n", wm, wmed, wp95,
           1000.0 / wm);
    if (o.backend == BK_GPU)
        printf("  kernel mean %.2f ms  median %.2f ms                ->  %.2f FPS (kernel only)\n",
               km, kmed, 1000.0 / km);
    if (o.csv) {
        std::ifstream test(o.csv);
        bool exists = test.good();
        test.close();
        FILE* f = fopen(o.csv, "a");
        if (!f) { perror(o.csv); return 1; }
        if (!exists)
            fprintf(f, "backend,width,height,max_steps,frames,threads,mean_ms,median_ms,p95_ms,fps,"
                       "kernel_mean_ms,kernel_fps,device\n");
        fprintf(f, "%s,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,\"%s\"\n",
                backend_name(o.backend), o.width, o.height, o.max_steps, o.frames,
                o.backend == BK_GPU ? 0 : threads, wm, wmed, wp95, 1000.0 / wm, km, 1000.0 / km,
                dev.c_str());
        fclose(f);
    }
    return 0;
}

// ---------------------------------------------------------------- compare CPU vs GPU
static int run_compare(const Options& o) {
    need_gpu();
    RenderParams p = bench_params(o);
    size_t n = (size_t)o.width * o.height;
    std::vector<uint32_t> g(n), c(n);
    render_frame(BK_GPU, p, g.data(), 0, nullptr);
    render_frame(BK_CPU_MT, p, c.data(), o.threads, nullptr);
    double sum = 0; int maxd = 0; size_t bad = 0;
    std::vector<uint32_t> diff(n);
    for (size_t i = 0; i < n; ++i) {
        int m = 0;
        for (int ch = 0; ch < 3; ++ch) {
            int a = (g[i] >> (8 * ch)) & 255, b = (c[i] >> (8 * ch)) & 255;
            int d = abs(a - b);
            sum += d; m = std::max(m, d);
        }
        maxd = std::max(maxd, m);
        if (m > 8) ++bad;
        uint32_t v = (uint32_t)std::min(255, m * 8);
        diff[i] = v | (v << 8) | (v << 16) | 0xFF000000u;
    }
    double mean = sum / (3.0 * n);
    double frac = 100.0 * bad / n;
    printf("compare gpu vs cpu-mt @ %dx%d steps=%d\n", o.width, o.height, o.max_steps);
    printf("  mean |diff| = %.4f /255   max |diff| = %d   pixels with diff>8: %zu (%.3f%%)\n",
           mean, maxd, bad, frac);
    std::string base = std::string(o.outdir);
    write_ppm((base + "/compare_gpu.ppm").c_str(), g, o.width, o.height);
    write_ppm((base + "/compare_cpu.ppm").c_str(), c, o.width, o.height);
    write_ppm((base + "/compare_diff.ppm").c_str(), diff, o.width, o.height);
    // fast-math + chaotic rays near the photon sphere allow a few differing pixels
    bool ok = mean < 0.5 && frac < 0.5;
    printf("  %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int run_screenshot(const Options& o) {
    if (o.backend == BK_GPU) need_gpu();
    RenderParams p = bench_params(o);
    std::vector<uint32_t> buf((size_t)o.width * o.height);
    double ms = render_frame(o.backend, p, buf.data(), o.threads, nullptr);
    write_ppm(o.screenshot, buf, o.width, o.height);
    printf("wrote %s (%s, %.1f ms)\n", o.screenshot, backend_name(o.backend), ms);
    return 0;
}

// ---------------------------------------------------------------- interactive (X11/GLX)
typedef void (*SwapIntervalEXT)(Display*, GLXDrawable, int);
typedef int (*SwapIntervalMESA)(unsigned int);

static int run_interactive(Options o) {
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) { fprintf(stderr, "cannot open X display (DISPLAY not set?)\n"); return 1; }
    int attrs[] = {GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8,
                   GLX_BLUE_SIZE, 8, None};
    XVisualInfo* vi = glXChooseVisual(dpy, DefaultScreen(dpy), attrs);
    if (!vi) { fprintf(stderr, "no suitable GLX visual\n"); return 1; }
    Window root = RootWindow(dpy, vi->screen);
    XSetWindowAttributes swa;
    memset(&swa, 0, sizeof(swa));
    swa.colormap = XCreateColormap(dpy, root, vi->visual, AllocNone);
    swa.event_mask = KeyPressMask | KeyReleaseMask | ButtonPressMask | ButtonReleaseMask |
                     PointerMotionMask | StructureNotifyMask | FocusChangeMask;
    Window win = XCreateWindow(dpy, root, 0, 0, o.width, o.height, 0, vi->depth, InputOutput,
                               vi->visual, CWColormap | CWEventMask, &swa);
    Atom wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XStoreName(dpy, win, "Black Hole");
    XMapWindow(dpy, win);
    Bool det;
    XkbSetDetectableAutoRepeat(dpy, True, &det);  // no fake KeyRelease on auto-repeat

    GLXContext ctx = glXCreateContext(dpy, vi, nullptr, True);
    glXMakeCurrent(dpy, win, ctx);
    // disable vsync so FPS reflects render speed
    if (auto f = (SwapIntervalEXT)glXGetProcAddress((const GLubyte*)"glXSwapIntervalEXT"))
        f(dpy, win, 0);
    else if (auto m = (SwapIntervalMESA)glXGetProcAddress((const GLubyte*)"glXSwapIntervalMESA"))
        m(0);

    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glEnable(GL_TEXTURE_2D);

    bool gpu_ok = false;
    {
        std::string err;
        gpu_ok = gpu_init(&err);
        if (!gpu_ok) {
            fprintf(stderr, "CUDA unavailable (%s) -> using cpu-mt\n", err.c_str());
            if (o.backend == BK_GPU) o.backend = BK_CPU_MT;
        }
    }
    gpu_set_block(o.bx, o.by);

    int win_w = o.width, win_h = o.height;
    // quality presets: render scale, max steps
    const float q_scale[3] = {0.5f, 1.0f, 1.0f};
    const int q_steps[3] = {250, o.max_steps, std::max(o.max_steps, 1000)};
    int quality = 1;
    Camera cam = Camera::initial();
    bool keys[512] = {false};
    bool dragging = false;
    int last_mx = 0, last_my = 0;
    float sim_time = 0.0f;
    bool paused = false;
    std::vector<uint32_t> buf;
    int tex_w = 0, tex_h = 0;
    double last = now_ms(), title_t = last;
    double acc_frame = 0, acc_render = 0, acc_kernel = 0;
    int acc_n = 0;
    bool running = true;
    auto kidx = [](KeySym k) -> int {
        switch (k) {
            case XK_w: return 'w'; case XK_a: return 'a'; case XK_s: return 's';
            case XK_d: return 'd'; case XK_q: return 'q'; case XK_e: return 'e';
            case XK_Left: return 256; case XK_Right: return 257; case XK_Up: return 258;
            case XK_Down: return 259; case XK_Shift_L: case XK_Shift_R: return 260;
            default: return -1;
        }
    };

    while (running) {
        while (XPending(dpy)) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            switch (ev.type) {
                case ClientMessage:
                    if ((Atom)ev.xclient.data.l[0] == wm_delete) running = false;
                    break;
                case ConfigureNotify:
                    win_w = std::max(1, ev.xconfigure.width);
                    win_h = std::max(1, ev.xconfigure.height);
                    break;
                case FocusOut:
                    memset(keys, 0, sizeof(keys));
                    dragging = false;
                    break;
                case KeyPress:
                case KeyRelease: {
                    KeySym k = XLookupKeysym(&ev.xkey, 0);
                    bool down = ev.type == KeyPress;
                    int i = kidx(k);
                    if (i >= 0) keys[i] = down;
                    if (!down) break;
                    if (k == XK_Escape) running = false;
                    else if (k == XK_Tab) {
                        o.backend = (o.backend + 1) % 3;
                        if (o.backend == BK_GPU && !gpu_ok) o.backend = BK_CPU_MT;
                        acc_n = 0; acc_frame = acc_render = acc_kernel = 0;
                    } else if (k == XK_1 || k == XK_2 || k == XK_3) quality = (int)(k - XK_1);
                    else if (k == XK_r) cam = Camera::initial();
                    else if (k == XK_space) paused = !paused;
                    break;
                }
                case ButtonPress:
                    if (ev.xbutton.button == 1 || ev.xbutton.button == 3) {
                        dragging = true;
                        last_mx = ev.xbutton.x; last_my = ev.xbutton.y;
                    }
                    break;
                case ButtonRelease:
                    if (ev.xbutton.button == 1 || ev.xbutton.button == 3) dragging = false;
                    break;
                case MotionNotify:
                    if (dragging) {
                        int dx = ev.xmotion.x - last_mx, dy = ev.xmotion.y - last_my;
                        cam.rotate(dx * 0.004f, -dy * 0.004f);
                        last_mx = ev.xmotion.x; last_my = ev.xmotion.y;
                    }
                    break;
            }
        }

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

        int rw = std::max(16, (int)(win_w * q_scale[quality]));
        int rh = std::max(16, (int)(win_h * q_scale[quality]));
        RenderParams p = default_params(rw, rh);
        p.max_steps = q_steps[quality];
        p.time = sim_time;
        cam.apply(p);
        if ((int)buf.size() != rw * rh) buf.resize((size_t)rw * rh);

        double kms = 0;
        double rms = render_frame(o.backend, p, buf.data(), o.threads, &kms);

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
        glXSwapBuffers(dpy, win);

        double frame_ms = now_ms() - t;
        acc_frame += frame_ms; acc_render += rms; acc_kernel += kms; ++acc_n;
        if (t - title_t > 300.0 && acc_n > 0) {
            char title[256];
            float r = length(cam.pos);
            const char* qn[3] = {"low", "med", "high"};
            if (o.backend == BK_GPU)
                snprintf(title, sizeof title,
                         "Black Hole | GPU %s | %dx%d %s | %.1f FPS | kernel %.1f ms | r=%.1f",
                         gpu_name().c_str(), rw, rh, qn[quality], 1000.0 * acc_n / acc_frame,
                         acc_kernel / acc_n, r);
            else
                snprintf(title, sizeof title,
                         "Black Hole | %s (%d thr) | %dx%d %s | %.1f FPS | render %.1f ms | r=%.1f",
                         o.backend == BK_CPU ? "CPU" : "CPU-MT",
                         o.backend == BK_CPU ? 1 : (o.threads > 0 ? o.threads : cpu_max_threads()),
                         rw, rh, qn[quality], 1000.0 * acc_n / acc_frame, acc_render / acc_n, r);
            XStoreName(dpy, win, title);
            printf("\r%s   ", title);
            fflush(stdout);
            title_t = t;
            acc_n = 0; acc_frame = acc_render = acc_kernel = 0;
        }
    }
    printf("\n");
    gpu_shutdown();
    glXMakeCurrent(dpy, None, nullptr);
    glXDestroyContext(dpy, ctx);
    XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
    return 0;
}

int main(int argc, char** argv) {
    Options o = parse(argc, argv);
    gpu_set_block(o.bx, o.by);
    if (o.bench) return run_bench(o);
    if (o.compare) return run_compare(o);
    if (o.screenshot) return run_screenshot(o);
    return run_interactive(o);
}
