#!/usr/bin/env python3
"""Markdown tables from results/bench.csv: GPU optimization ablation and CPU vs GPU."""
import csv, sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/bench.csv"
rows = list(csv.DictReader(open(path)))
by = {}
for r in rows:
    by[(r["view"], int(r["width"]), int(r["height"]), r["backend"])] = r

def get(view, w, h, b, col):
    r = by.get((view, w, h, b))
    return float(r[col]) if r else None

def fmt(x, f="{:.2f}"):
    return "—" if x is None else f.format(x)

sizes = sorted({(int(r["width"]), int(r["height"])) for r in rows}, key=lambda s: s[0] * s[1])
GPU = ["gpu-baseline", "gpu-fastmath", "gpu-tiled", "gpu"]

for view in ["default", "close-up"]:
    vs = [s for s in sizes if get(view, *s, "gpu", "fps")]
    if not vs:
        continue
    print(f"\n### GPU optimization steps, view `{view}` (median kernel time in ms; frame time includes the copy)\n")
    print("| Resolution | baseline kernel | + fast-math | + warp tiles | optimized kernel | baseline frame | optimized frame | copy pageable → pinned | speedup (frame) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for w, h in vs:
        k = [get(view, w, h, b, "kernel_median_ms") for b in GPU]
        fb, fo = get(view, w, h, "gpu-baseline", "median_ms"), get(view, w, h, "gpu", "median_ms")
        cb, co = get(view, w, h, "gpu-tiled", "copy_mean_ms"), get(view, w, h, "gpu", "copy_mean_ms")
        print(f"| {w}×{h} | {fmt(k[0])} | {fmt(k[1])} | {fmt(k[2])} | {fmt(k[3])} | {fmt(fb)} | {fmt(fo)} "
              f"| {fmt(cb, '{:.3f}')} → {fmt(co, '{:.3f}')} | **{fmt(fb / fo, '{:.2f}')}×** |")

print("\n### CPU vs GPU, view `default` (frames per second, full frame incl. copy)\n")
print("| Resolution | CPU 1 thread | CPU all threads | GPU baseline | GPU optimized | optimized vs CPU 1T | optimized vs CPU-MT |")
print("|---|---|---|---|---|---|---|")
for w, h in sizes:
    c1, cm = get("default", w, h, "cpu", "fps"), get("default", w, h, "cpu-mt", "fps")
    gb, go = get("default", w, h, "gpu-baseline", "fps"), get("default", w, h, "gpu", "fps")
    if go is None:
        continue
    s1 = f"{go / c1:.0f}×" if c1 else "—"
    sm = f"{go / cm:.1f}×" if cm else "—"
    print(f"| {w}×{h} | {fmt(c1)} | {fmt(cm, '{:.1f}')} | {fmt(gb, '{:.1f}')} | {fmt(go, '{:.1f}')} | {s1} | {sm} |")
