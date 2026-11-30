#!/usr/bin/env bash
# Benchmark every backend on the same fixed scene at several sizes -> results/bench.csv
#   GPU variants (baseline -> fastmath -> tiled -> optimized): 5 sizes, 200 timed frames each
#   CPU multi-thread: 4 sizes, 20 frames; CPU single thread: 3 sizes, 3 frames (slow)
#   + all GPU variants on the heavier "close-up" view at 1280x720
# Every run does warm-up frames first (5 GPU / 1 CPU) and reports mean/median/p95/std.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=./build/blackhole
CSV=results/bench.csv
mkdir -p results
rm -f "$CSV"
GPU="gpu-baseline gpu-fastmath gpu-tiled gpu"
for res in 640x360 1280x720 1920x1080 2560x1440 3840x2160; do
  for b in $GPU; do $BIN --bench --backend $b --res $res --frames 200 --csv "$CSV"; done
  case $res in
    3840x2160) ;;
    *) $BIN --bench --backend cpu-mt --res $res --frames 20 --csv "$CSV" ;;
  esac
  case $res in
    640x360|1280x720|1920x1080) $BIN --bench --backend cpu --res $res --frames 3 --csv "$CSV" ;;
  esac
done
for b in $GPU; do $BIN --bench --backend $b --res 1280x720 --view 1 --frames 200 --csv "$CSV"; done
echo
python3 scripts/summary.py "$CSV" | tee results/summary.md
python3 scripts/plot.py "$CSV"
