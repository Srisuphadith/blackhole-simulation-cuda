#!/usr/bin/env bash
# Figures for the LaTeX report -> report/figures/
# Needs: results/bench.csv (make bench) and results/compare/*.ppm (make test)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p report/figures
python3 scripts/plot.py results/bench.csv --outdir report/figures --small
python3 - <<'PY'
from PIL import Image
for v in ["default", "close-up", "edge-on", "top-down", "far"]:
    Image.open(f"results/compare/{v}_gpu.ppm").save(f"report/figures/view_{v}.png")
Image.open("results/compare/close-up_diff_x16.ppm").save("report/figures/diff_close-up.png")
Image.open("results/screenshot.png").save("report/figures/screenshot.png")
print("wrote report/figures/view_*.png, diff_close-up.png, screenshot.png")
PY
