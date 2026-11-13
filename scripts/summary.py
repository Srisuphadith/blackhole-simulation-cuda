#!/usr/bin/env python3
"""Print a Markdown table (FPS + speedups) from results/bench.csv."""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/bench.csv")))
by = {}
for r in rows:
    by.setdefault((int(r["width"]), int(r["height"])), {})[r["backend"]] = r
print("| Resolution | CPU 1 thread | CPU-MT | GPU (frame) | GPU (kernel only) | GPU vs CPU 1T | GPU vs CPU-MT |")
print("|---|---|---|---|---|---|---|")
for (w, h), b in sorted(by.items()):
    c, m, g = b.get("cpu"), b.get("cpu-mt"), b.get("gpu")
    f = lambda r: float(r["fps"]) if r else float("nan")
    print(f"| {w}x{h} | {f(c):.2f} fps | {f(m):.1f} fps | {f(g):.1f} fps | "
          f"{float(g['kernel_fps']) if g else float('nan'):.1f} fps | "
          f"{f(g)/f(c):.0f}x | {f(g)/f(m):.1f}x |")
