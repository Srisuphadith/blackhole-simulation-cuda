#!/usr/bin/env bash
# Collect profiling evidence for every GPU variant -> results/profile/
#
# What works on our machine (GTX 1050 = Pascal sm_61):
#   - nvprof timeline (--print-gpu-summary): kernel and memcpy times measured by the CUDA profiler
#   - ptxas register usage, SASS instruction mix (cuobjdump), --warp-stats (SIMT efficiency)
# Not available: Nsight Compute (ncu) dropped Pascal support; nsys report import is broken in the
# Ubuntu package; nvprof hardware counters (--metrics) fail with "Internal profiling error 4211:27"
# on our GTX 1050 + driver 580, even as root (see scripts/profile_metrics.sh and its logs).
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=./build/blackhole
OUT=results/profile
mkdir -p "$OUT"

echo "[1/6] registers (ptxas)"
grep -h "registers" build/ptxas_baseline.log build/ptxas_optimized.log > "$OUT/ptxas_registers.txt"
cat "$OUT/ptxas_registers.txt"

echo "[2/6] SASS instruction mix"
python3 scripts/sass_stats.py build/kernel_baseline.o build/kernel_optimized.o | tee "$OUT/sass_summary.txt"

echo "[3/6] nvprof GPU timeline, 1280x720, 20 frames per variant"
for b in gpu-baseline gpu-fastmath gpu-tiled gpu; do
  nvprof --print-gpu-summary $BIN --bench --backend $b --res 1280x720 --frames 20 --warmup 2 \
    > "$OUT/nvprof_$b.txt" 2>&1
  echo "  $b:"; grep -E "trace_kernel|memcpy" "$OUT/nvprof_$b.txt" | sed 's/^ *GPU activities://' | awk '{$1=$1; print "    " $0}'
done

echo "[4/6] warp statistics (SIMT efficiency + throughput)"
for v in 0 1; do
  $BIN --warp-stats --res 1280x720 --view $v | tee "$OUT/warp_stats_view$v.txt"
done
echo "[5/6] occupancy experiment (register cap -> 100% occupancy)"
./scripts/occupancy_experiment.sh

echo "[6/6] compute-sanitizer memcheck, every GPU variant (odd size 333x187 to hit the edge checks)"
: > "$OUT/sanitizer.txt"
for b in gpu-baseline gpu-fastmath gpu-tiled gpu; do
  echo "== $b" >> "$OUT/sanitizer.txt"
  compute-sanitizer --tool memcheck $BIN --bench --backend $b --res 333x187 --frames 1 --warmup 0 \
    2>&1 | grep "ERROR SUMMARY" | tee -a "$OUT/sanitizer.txt"
done
echo "done -> $OUT/"
