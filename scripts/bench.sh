#!/usr/bin/env bash
# Run every backend at every resolution with the same fixed camera -> results/bench.csv
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=./build/blackhole
CSV=results/bench.csv
mkdir -p results
rm -f "$CSV"
for res in 640x360 1280x720 1920x1080; do
  $BIN --bench --backend gpu    --res "$res" --frames 200 --csv "$CSV"
  $BIN --bench --backend cpu-mt --res "$res" --frames 20  --csv "$CSV"
  $BIN --bench --backend cpu    --res "$res" --frames 3   --csv "$CSV"
done
echo
python3 scripts/summary.py "$CSV"
