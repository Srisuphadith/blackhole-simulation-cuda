# CLAUDE.md

คู่มือสำหรับ Claude Code เวลาทำงานในโปรเจกต์นี้

## เป้าหมายโปรเจกต์

จำลองภาพหลุมดำ Schwarzschild แบบ real-time ด้วย geodesic ray tracing
- interactive: เดินกล้องด้วย WASD + เมาส์ (หน้าต่าง X11/GLX)
- มี 3 backend ที่ **ให้ภาพเหมือนกัน**: `gpu` (CUDA), `cpu-mt` (OpenMP), `cpu` (1 thread)
- จุดประสงค์หลัก: วัดและเปรียบเทียบ FPS ระหว่าง GPU กับ CPU ให้ยุติธรรมและทำซ้ำได้

## สภาพแวดล้อม

- GPU: **GTX 1050, 2 GB, Pascal `sm_61`** → `-arch=sm_61`; CPU: i7-14700K (28 threads)
- CUDA 12.4 จาก Ubuntu package (`/usr/bin/nvcc`, header ที่ `/usr/include`), driver 580
- **host compiler ต้องเป็น `g++-13`** (CUDA 12.4 ไม่รองรับ gcc 15 ที่เป็น default)
- ไม่มี GLFW/GLEW/cmake และไม่มีสิทธิ์ sudo → ใช้ Xlib + GLX + legacy OpenGL โดยตรง, build ด้วย Makefile
- desktop เป็น Wayland แต่มี XWayland (`DISPLAY=:0`) — หน้าต่างทำงานได้
- ไม่มี `xdotool` → ทดสอบปุ่มกดอัตโนมัติไม่ได้; logic กล้องทดสอบใน `test_physics`

## คำสั่งหลัก

```bash
make                 # build -> build/blackhole (พิมพ์จำนวน register ของ kernel ด้วย)
make test            # test_physics (CPU, IEEE เต็ม) + --compare GPU vs CPU ที่ 640x360
make bench           # scripts/bench.sh -> results/bench.csv + ตาราง markdown
make debug           # -G -O0
./build/blackhole --screenshot results/shot.ppm   # ดูภาพ: แปลงเป็น PNG ด้วย python3 PIL แล้ว Read
compute-sanitizer ./build/blackhole --bench --backend gpu --res 320x180 --frames 2 --warmup 0
```

## สถาปัตยกรรม

- `src/physics.h` — **แหล่งความจริงเดียว** ของฟิสิกส์และการให้สี ทุกฟังก์ชันเป็น `BH_HD`
  (`__host__ __device__ inline` ตอน nvcc, `inline` ตอน g++) ทุก backend เรียก `trace_pixel()` ตัวเดียวกัน
  — ห้ามเขียนฟิสิกส์ซ้ำในไฟล์อื่น
- `src/render_cuda.cu` — kernel 1 thread/pixel → `cudaMemcpy` กลับ host (ยังไม่ใช้ GL interop)
- `src/render_cpu.cpp` — `#pragma omp parallel for schedule(dynamic, 4) num_threads(nt)`; `cpu` = nt 1
- `src/main.cpp` — X11/GLX loop (vsync ปิด), input, `--bench`, `--compare`, `--screenshot`
- `src/camera.h` — yaw/pitch (yaw 0 = มอง −z), กันกล้องเข้าใกล้กว่า r = 1.3
- `RenderParams` เป็น POD ส่งเข้า kernel by value — ถ้าเพิ่ม field ต้องให้ทั้ง g++ และ nvcc เห็น layout เดียวกัน

## กฎฟิสิกส์ / ตัวเลข

- หน่วย `r_s = 1` (M = 0.5): horizon r = 1, photon sphere 1.5, ISCO 3, b_c = 3√3/2
- สมการ: `a = -1.5 * h2 * x / |x|^5`, `h2 = |x × v|²` คำนวณครั้งเดียวต่อเส้นแสง
- step: `dt = step_scale * r / |v|` (default 0.05) — ถ้าเปลี่ยนต้องให้ test convergence ยังผ่าน
- กล้องคือ static observer: `static_to_coord_dir()` ย่อส่วน radial ด้วย √(1−1/r) — อย่าลบทิ้ง
  ไม่งั้นขนาดเงาผิด ~2.5% ที่ D = 20
- ใช้ `float` ทั้งหมด (FP64 บน GTX 1050 ช้า ~32×) ยกเว้นในเทสต์ที่ใช้ double เป็นค่าอ้างอิง
- จาน: alpha-blend ทุกครั้งที่ตัดระนาบ y = 0 หยุดเมื่อ alpha > 0.995

## กฎการ benchmark

- ทุก backend ใช้มุมกล้อง `Camera::initial()`, ความละเอียด, `max_steps`, `time = 0` เหมือนกัน
- warm-up: GPU 5 เฟรม / CPU 1 เฟรม; รายงาน mean/median/p95 และ GPU kernel time แยกจาก frame time
- **ห้ามใส่ตัวเลขลง README ที่ไม่ได้มาจาก `make bench` จริง** — ถ้าแก้โค้ดที่กระทบความเร็ว ให้รันใหม่แล้วอัปเดตตาราง
- ผลล่าสุด (1280×720): GPU 112 fps, CPU-MT 9.2 fps, CPU-1T 0.46 fps

## ข้อจำกัดของ GTX 1050

- kernel ใช้ 40 registers, ไม่มี spill — ตรวจจาก output ของ `make` หลังแก้ physics.h
- จอต่อกับ GPU ตัวนี้ → kernel ที่รันนานเกิน ~2 วินาทีโดน watchdog; ระวังเมื่อเพิ่ม `--steps` มาก ๆ ที่ 4K

## สไตล์โค้ด

- C++17; header ใช้ `#pragma once`; ทุก CUDA call ผ่าน `CUDA_CHECK`
- ไม่เพิ่ม dependency นอกจาก CUDA runtime, Xlib, GLX/OpenGL, OpenMP
- คอมเมนต์ภาษาอังกฤษหรือไทย ชื่อตัวแปรภาษาอังกฤษ

## เมื่อแก้โค้ดเสร็จ

1. `make` ต้องไม่มี warning ใหม่
2. `make test` ต้องผ่านทั้งหมด (physics + compare)
3. ถ้าแก้การให้สี/ฉาก ให้ render screenshot แล้วดูภาพจริงก่อนส่งงาน
4. ถ้ากระทบประสิทธิภาพ → `make bench` แล้วอัปเดต README
