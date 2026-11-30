
### GPU optimization steps, view `default` (median kernel time in ms; frame time includes the copy)

| Resolution | baseline kernel | + fast-math | + warp tiles | optimized kernel | baseline frame | optimized frame | copy pageable → pinned | speedup (frame) |
|---|---|---|---|---|---|---|---|---|
| 640×360 | 4.89 | 2.30 | 2.07 | 2.07 | 5.04 | 2.18 | 0.146 → 0.080 | **2.32×** |
| 1280×720 | 18.00 | 8.59 | 8.28 | 8.32 | 18.44 | 8.60 | 0.431 → 0.286 | **2.14×** |
| 1920×1080 | 39.31 | 18.67 | 17.87 | 17.87 | 40.20 | 18.50 | 0.906 → 0.644 | **2.17×** |
| 2560×1440 | 67.43 | 32.49 | 31.56 | 31.79 | 69.01 | 32.90 | 1.511 → 1.103 | **2.10×** |
| 3840×2160 | 149.34 | 72.68 | 70.72 | 71.00 | 152.76 | 73.47 | 3.315 → 2.466 | **2.08×** |

### GPU optimization steps, view `close-up` (median kernel time in ms; frame time includes the copy)

| Resolution | baseline kernel | + fast-math | + warp tiles | optimized kernel | baseline frame | optimized frame | copy pageable → pinned | speedup (frame) |
|---|---|---|---|---|---|---|---|---|
| 1280×720 | 23.53 | 11.13 | 10.31 | 10.39 | 23.96 | 10.68 | 0.420 → 0.283 | **2.24×** |

### CPU vs GPU, view `default` (frames per second, full frame incl. copy)

| Resolution | CPU 1 thread | CPU all threads | GPU baseline | GPU optimized | optimized vs CPU 1T | optimized vs CPU-MT |
|---|---|---|---|---|---|---|
| 640×360 | 1.84 | 34.6 | 198.7 | 461.3 | 251× | 13.3× |
| 1280×720 | 0.46 | 9.3 | 53.5 | 115.4 | 250× | 12.5× |
| 1920×1080 | 0.21 | 4.4 | 24.9 | 53.2 | 256× | 12.2× |
| 2560×1440 | — | 2.4 | 14.5 | 30.4 | — | 12.4× |
| 3840×2160 | — | — | 6.5 | 13.6 | — | — |
