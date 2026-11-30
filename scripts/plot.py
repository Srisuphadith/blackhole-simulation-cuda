#!/usr/bin/env python3
"""Figures for the report from results/bench.csv -> results/plots/*.png"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="results/bench.csv")
ap.add_argument("--outdir", default="results/plots")
ap.add_argument("--small", action="store_true", help="one-column size for the IEEE report")
args = ap.parse_args()
rows = [r for r in csv.DictReader(open(args.csv)) if r["view"] == "default"]
OUT = args.outdir
os.makedirs(OUT, exist_ok=True)
SIZE = (3.5, 2.6) if args.small else (6.4, 4.2)
if args.small:
    plt.rcParams.update({"font.size": 7, "legend.fontsize": 6, "axes.titlesize": 8})
LABEL = {"cpu": "CPU, 1 thread", "cpu-mt": "CPU, 28 threads (OpenMP)", "gpu-baseline": "GPU baseline",
         "gpu-fastmath": "GPU + fast-math", "gpu-tiled": "GPU + fast-math + warp tiles",
         "gpu": "GPU optimized (+ pinned copy)"}
STYLE = {"cpu": ("#7f7f7f", "s--"), "cpu-mt": ("#bcbd22", "D--"), "gpu-baseline": ("#d62728", "o-"),
         "gpu-fastmath": ("#ff7f0e", "^-"), "gpu-tiled": ("#2ca02c", "v-"), "gpu": ("#1f77b4", "o-")}

RESNAME = {0.2304: "360p", 0.9216: "720p", 2.0736: "1080p", 3.6864: "1440p", 8.2944: "4K"}

def size_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(list(RESNAME))
    ax.set_xticklabels([f"{n}\n{mp:.2f} MP" for mp, n in RESNAME.items()], fontsize=(6 if args.small else 8))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Image size")

def series(b, col):
    pts = sorted(((int(r["width"]) * int(r["height"]) / 1e6, float(r[col])) for r in rows if r["backend"] == b))
    return [p[0] for p in pts], [p[1] for p in pts]

# Fig 1: frame time vs image size (log-log), all backends
fig, ax = plt.subplots(figsize=SIZE)
for b in ["cpu", "cpu-mt", "gpu-baseline", "gpu"]:
    x, y = series(b, "median_ms")
    c, m = STYLE[b]
    ax.plot(x, y, m, color=c, label=LABEL[b])
size_axis(ax); ax.set_yscale("log")
ax.set_ylabel("Median frame time (ms, incl. D2H copy)")
ax.set_title("Frame time vs. image size (GTX 1050 vs i7-14700K)")
ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=(6 if args.small else 8))
fig.tight_layout(); fig.savefig(f"{OUT}/runtime_vs_size.png", dpi=300)

# Fig 2: speedup of each GPU optimization step over the GPU baseline (kernel time)
fig, ax = plt.subplots(figsize=SIZE)
xb, yb = series("gpu-baseline", "kernel_median_ms")
for b in ["gpu-fastmath", "gpu-tiled"]:
    x, y = series(b, "kernel_median_ms")
    c, m = STYLE[b]
    ax.plot(x, [a / v for a, v in zip(yb, y)], m, color=c, label=LABEL[b] + " (kernel)")
xo, yo = series("gpu", "median_ms")
_, ybf = series("gpu-baseline", "median_ms")
ax.plot(xo, [a / v for a, v in zip(ybf, yo)], "o-", color=STYLE["gpu"][0], label=LABEL["gpu"] + " (frame)")
ax.axhline(1.0, color="k", lw=0.8)
size_axis(ax); ax.set_ylim(0, None)
ax.set_ylabel("Speedup over GPU baseline (×)")
ax.set_title("Effect of each optimization")
ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=(6 if args.small else 8))
fig.tight_layout(); fig.savefig(f"{OUT}/speedup_optimizations.png", dpi=300)

# Fig 3: FPS at 1280x720, all backends (bar, log scale)
order = ["cpu", "cpu-mt", "gpu-baseline", "gpu-fastmath", "gpu-tiled", "gpu"]
vals = {r["backend"]: float(r["fps"]) for r in rows if r["width"] == "1280" and r["height"] == "720"}
order = [b for b in order if b in vals]
fig, ax = plt.subplots(figsize=SIZE)
bars = ax.bar(range(len(order)), [vals[b] for b in order], color=[STYLE[b][0] for b in order])
for i, b in enumerate(order):
    ax.text(i, vals[b] * 1.1, f"{vals[b]:.1f}", ha="center", fontsize=(6 if args.small else 8))
SHORT = {"cpu": "CPU\n1 thread", "cpu-mt": "CPU\n28 threads", "gpu-baseline": "GPU\nbaseline",
         "gpu-fastmath": "GPU\n+fast-math", "gpu-tiled": "GPU\n+warp tiles", "gpu": "GPU optimized\n(+pinned)"}
ax.set_xticks(range(len(order))); ax.set_xticklabels([SHORT[b] for b in order], fontsize=(6 if args.small else 8))
ax.set_yscale("log"); ax.set_ylabel("Frames per second (log scale)")
ax.set_title("Throughput at 1280×720")
fig.tight_layout(); fig.savefig(f"{OUT}/fps_1280x720.png", dpi=300)
print(f"wrote {OUT}/runtime_vs_size.png, speedup_optimizations.png, fps_1280x720.png")
