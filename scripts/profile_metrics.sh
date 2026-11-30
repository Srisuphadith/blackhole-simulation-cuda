#!/usr/bin/env bash
# Hardware performance counters with nvprof. Needs root on this machine because the NVIDIA driver
# restricts GPU counters to admins (RmProfilingAdminOnly=1). Run:  sudo ./scripts/profile_metrics.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/profile
mkdir -p "$OUT"
METRICS=achieved_occupancy,warp_execution_efficiency,branch_efficiency,inst_executed,ipc,\
flop_count_sp,flop_count_sp_special,inst_fp_32,inst_integer,inst_control,\
single_precision_fu_utilization,special_fu_utilization,issue_slot_utilization,stall_exec_dependency
for b in gpu-baseline gpu-fastmath gpu-tiled; do
  nvprof --metrics "$METRICS" ./build/blackhole --bench --backend $b --res 1280x720 --frames 1 --warmup 0 \
    > "$OUT/nvprof_metrics_$b.txt" 2>&1
  echo "== $b"; grep -E "trace_kernel|^\s+1\s" "$OUT/nvprof_metrics_$b.txt" || cat "$OUT/nvprof_metrics_$b.txt"
done
