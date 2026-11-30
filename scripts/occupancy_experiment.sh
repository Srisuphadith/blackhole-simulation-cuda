#!/usr/bin/env bash
# Experiment: is the kernel limited by occupancy?  Rebuild the optimized kernel with a register cap
# (-maxrregcount=32 -> 100% theoretical occupancy) and compare with the normal build (39 regs, 75%).
# Result on GTX 1050: higher occupancy is NOT faster -> the kernel is limited by instruction
# throughput (math), not by latency hiding. Output: results/profile/occupancy_experiment.txt
set -euo pipefail
cd "$(dirname "$0")/.."
EXP=build/exp
mkdir -p "$EXP" results/profile
OUT=results/profile/occupancy_experiment.txt
: > "$OUT"
for regs in 0 32; do
  flag=""; [ "$regs" != 0 ] && flag="-maxrregcount=$regs"
  nvcc -std=c++17 -O3 -arch=${ARCH:-sm_61} -ccbin g++-13 --use_fast_math $flag -c src/kernel_optimized.cu \
       -o "$EXP/kernel_optimized_$regs.o"
  g++-13 -o "$EXP/blackhole_$regs" build/main.o build/render_cpu.o build/render_ref.o build/render_cuda.o \
       build/kernel_baseline.o "$EXP/kernel_optimized_$regs.o" -lcudart -lX11 -lGL -fopenmp
  echo "== register cap: ${regs/#0/none}" | tee -a "$OUT"
  "$EXP/blackhole_$regs" --bench --backend gpu-tiled --res 1280x720 --frames 200 | grep -E "kernel|registers" | tee -a "$OUT"
done
