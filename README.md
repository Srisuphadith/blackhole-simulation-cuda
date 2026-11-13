# Black Hole Simulation — CUDA vs CPU

จำลองภาพหลุมดำ Schwarzschild (ไม่หมุน) แบบ real-time ด้วยการ **ray tracing ตามเส้น geodesic ของแสง**
ในกาลอวกาศโค้ง พร้อมจานสะสมมวล (accretion disk) และพื้นหลังดาว — เดินกล้องได้ด้วย **WASD + เมาส์**
และวัดผลเทียบความเร็ว **GPU (CUDA, GTX 1050)** กับ **CPU (single-thread / multi-thread)** เป็น FPS

![screenshot](results/screenshot.png)

---

## ผลลัพธ์ Benchmark (วัดจริง)

กล้องตำแหน่งเดียวกัน, `max_steps = 400`, ภาพทุก backend เหมือนกัน (ตรวจด้วย `--compare`)

- GPU: **NVIDIA GeForce GTX 1050** (2 GB, sm_61), CUDA 12.4, driver 580
- CPU: **Intel Core i7-14700K** (20 cores / 28 threads), g++-13 `-O3 -march=native -ffast-math`, OpenMP

| ความละเอียด | CPU 1 thread | CPU 28 threads | **GPU GTX 1050** | GPU (kernel อย่างเดียว) | GPU เร็วกว่า CPU-1T | GPU เร็วกว่า CPU-MT |
|---|---|---|---|---|---|---|
| 640×360   | 1.86 fps | 34.7 fps | **386.5 fps** | 408.4 fps | **208×** | **11.2×** |
| 1280×720  | 0.46 fps | 9.2 fps  | **112.0 fps** | 117.4 fps | **246×** | **12.1×** |
| 1920×1080 | 0.20 fps | 4.3 fps  | **52.6 fps**  | 55.0 fps  | **258×** | **12.2×** |

- "GPU (frame)" = เวลารวม kernel + copy ภาพกลับมาที่ CPU, "kernel อย่างเดียว" วัดด้วย `cudaEvent`
- โหมด interactive (มีหน้าต่าง + แสดงผล OpenGL) ที่ 1280×720 ได้ประมาณ **~103 FPS** บน GPU
- ไฟล์ดิบ: [results/bench.csv](results/bench.csv) — รันซ้ำได้ด้วย `make bench`
- ฝั่ง CPU เป็นโค้ด scalar (ไม่ได้เขียน SIMD เอง) — ถ้าทำ AVX2 เอง CPU-MT น่าจะเร็วขึ้นได้อีก

---

## ฟิสิกส์

แต่ละ pixel = แสง 1 เส้นที่ยิงย้อนจากกล้อง แล้ว integrate ไปตามเส้น geodesic:

- ตกเข้า **event horizon** (r < r_s) → สีดำ (เงาหลุมดำ)
- ตัด **ระนาบจาน** (y = 0) ในช่วง r = 3 (ISCO) ถึง 12 → สีจาน (โปร่งแสงบางส่วน จึงเห็นภาพซ้อนหลายชั้นได้)
- หนีออกไปไกล → สีพื้นหลังดาวจากทิศสุดท้าย (gravitational lensing เกิดขึ้นเอง)

สมการ (หน่วย r_s = 1) — รูปแบบ Cartesian ที่ให้วงโคจรเหมือน Schwarzschild null geodesic ทุกประการ
(`u'' + u = 1.5u²`, u = 1/r):

```
d²x/dλ² = -1.5 · h² · x / |x|⁵        h = |x × v| (คงที่ตลอดเส้นแสง)
```

- integrate ด้วย RK4, ขนาดก้าวปรับตาม r (`Δs ≈ 0.05·r`)
- กล้องเป็น *static observer*: แปลงทิศที่กล้องเห็นเป็นทิศในพิกัดด้วย `tan ψ_coord = tan ψ / √(1 − 1/r)`
- จาน: อุณหภูมิแบบ Shakura–Sunyaev `T ∝ r^-3/4 (1 − √(r_in/r))^1/4`, Doppler beaming (ความเร็ววงโคจร
  `β = √(0.5/(r−1))`) + gravitational redshift `√(1 − 1/r)` → ฝั่งที่วิ่งเข้าหากล้องสว่างและขาวกว่า

---

## การทดสอบความถูกต้อง

```bash
make test
```

| การทดสอบ | ค่าทฤษฎี | ผลที่ได้ |
|---|---|---|
| critical impact parameter (ขอบเงา) b_c = 3√3/2 | 2.59808 | 2.59807 |
| มุมเบนแสง b = 4, 10, 20, 50, 100 เทียบกับ integral แม่นตรง | เช่น b=10: 0.236136 rad | 0.236136 rad (ทุกค่าคลาด < 0.1%) |
| weak-field limit ของไอน์สไตน์ 2r_s/b ที่ b = 1000 | 0.002000 rad | 0.002003 rad |
| photon sphere r = 1.5 โคจรเป็นวงกลม (ครึ่งรอบ) | \|r − 1.5\| = 0 | 5.7e-6 |
| อนุรักษ์ h = \|x × v\| | drift 0 | 9.7e-7 |
| ขนาดเงาที่กล้องเห็นที่ระยะ D = 20, 6: `sin ψ = b_c √(1−1/D)/D` | 0.126955 / 0.406378 rad | ตรงกันถึงทศนิยม 6 ตำแหน่ง |
| ก้าว 0.05 (ที่ใช้เรนเดอร์) เทียบกับก้าว 0.005 | — | ทิศต่างกันสูงสุด 3.5e-4 rad |
| กล้อง: basis orthonormal, W เดินไปข้างหน้าจริง, เข้า horizon ไม่ได้ | — | ผ่าน |
| **ภาพ GPU เทียบ CPU** (640×360) | — | ต่างเฉลี่ย 0.0003/255, สูงสุด 4/255, ไม่มี pixel ที่ต่างเกิน 8 |
| `compute-sanitizer` memcheck | — | 0 errors |

---

## Dependencies

ใช้แค่ของที่มีมากับระบบ — ไม่ต้องลง GLFW/GLEW:

- CUDA Toolkit 12.4 (`nvcc`) + `g++-13` (CUDA 12.4 ยังไม่รองรับ gcc 15)
- Xlib + GLX + OpenGL (`libx11-dev`, `libgl-dev`), OpenMP (`libgomp`)
- Python 3 (แค่สำหรับสรุปตาราง benchmark)

## Build & Run

```bash
make                  # build -> build/blackhole
./build/blackhole     # เปิดหน้าต่าง interactive (default: GPU, 1280x720)
make test             # ทดสอบฟิสิกส์ + เทียบภาพ CPU/GPU
make bench            # benchmark ทุก backend × 3 ความละเอียด -> results/bench.csv
```

ตัวเลือก:

```bash
./build/blackhole --backend gpu|cpu-mt|cpu   # เลือกตัวเรนเดอร์
./build/blackhole --res 1920x1080            # ความละเอียด
./build/blackhole --steps 400                # จำนวนก้าวสูงสุดต่อเส้นแสง
./build/blackhole --threads 8                # จำนวน thread ของ cpu-mt
./build/blackhole --blocksize 16x8           # CUDA block size
./build/blackhole --bench --backend gpu --res 1280x720 --frames 200 [--csv out.csv]
./build/blackhole --compare --res 640x360    # เทียบภาพ GPU vs CPU -> results/compare_*.ppm
./build/blackhole --screenshot out.ppm       # เรนเดอร์ 1 เฟรมแบบไม่เปิดหน้าต่าง
```

## การควบคุม

| ปุ่ม | การทำงาน |
|---|---|
| `W` / `S` | เดินหน้า / ถอยหลัง (ตามทิศที่กล้องมอง) |
| `A` / `D` | เลื่อนซ้าย / ขวา |
| `Q` / `E` | ลง / ขึ้น |
| ลากเมาส์ (ปุ่มซ้ายหรือขวา) หรือ ลูกศร | หมุนมุมมอง |
| `Shift` | เคลื่อนที่เร็วขึ้น 3 เท่า |
| `Tab` | สลับ backend GPU → CPU-MT → CPU (เทียบ FPS สด ๆ) |
| `1` `2` `3` | คุณภาพ ต่ำ (ครึ่งความละเอียด) / กลาง / สูง (1000 steps) |
| `Space` | หยุด/เล่นการหมุนของจาน |
| `R` | รีเซ็ตกล้อง |
| `Esc` | ออก |

FPS, เวลา render/kernel, backend และระยะห่างจากหลุมดำ (r) แสดงบน title bar และใน terminal

---

## โครงสร้างโปรเจกต์

```
├── Makefile
├── src/
│   ├── physics.h       # ฟิสิกส์ทั้งหมด (__host__ __device__) — CPU และ GPU ใช้ชุดเดียวกัน
│   ├── camera.h        # กล้อง yaw/pitch + WASD
│   ├── render.h        # interface ของ backend
│   ├── render_cpu.cpp  # CPU: single thread / OpenMP
│   ├── render_cuda.cu  # CUDA kernel 1 thread ต่อ 1 pixel
│   └── main.cpp        # หน้าต่าง X11/GLX, input, --bench, --compare, --screenshot
├── tests/test_physics.cpp
├── scripts/bench.sh, scripts/summary.py
└── results/            # bench.csv, screenshot.png, compare_*.ppm
```

## ต่อยอดได้

- CUDA–OpenGL interop (PBO) แทนการ copy ภาพกลับ CPU (ประหยัดได้ราว 0.4 ms/เฟรม ที่ 720p)
- SIMD (AVX2) ฝั่ง CPU เพื่อให้การเทียบยุติธรรมยิ่งขึ้น
- Bloom, anti-aliasing, หลุมดำหมุน (Kerr)

## อ้างอิง

- O. James et al., *Gravitational lensing by spinning black holes in astrophysics, and in the movie Interstellar* (2015)
- J.-P. Luminet, *Image of a spherical black hole with thin accretion disk* (1979)
