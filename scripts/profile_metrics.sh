#!/usr/bin/env bash
# Hardware performance counters with nvprof -> results/profile/nvprof_metrics_*.txt
#
# On our machine the NVIDIA driver only lets root read GPU counters (RmProfilingAdminOnly=1).
# Without root, nvprof fails with "Internal profiling error 4211:27" / "No events/metrics were
# profiled". This script therefore re-runs itself with sudo when needed:
#     ./scripts/profile_metrics.sh          (asks for your sudo password)
# Output files are given back to the normal user afterwards.
set -uo pipefail
SELF="$(realpath "$0")"
cd "$(dirname "$SELF")/.."

if [ "$(id -u)" -ne 0 ]; then
  admin_only=$(grep -oP 'RmProfilingAdminOnly: \K\d' /proc/driver/nvidia/params 2>/dev/null || echo "?")
  if [ "$admin_only" != "0" ]; then
    echo "GPU counters need root here (RmProfilingAdminOnly=$admin_only) -> re-running with sudo"
    exec sudo -- "$SELF" "$@"
  fi
fi

[ -x ./build/blackhole ] || { echo "build/blackhole not found: run 'make' first (as your normal user)"; exit 1; }
NVPROF=$(command -v nvprof || echo /usr/bin/nvprof)
OUT=results/profile
mkdir -p "$OUT"

# Grouped so that one unsupported metric doesn't hide all the others
METRIC_GROUPS=(
  "achieved_occupancy,sm_efficiency,warp_execution_efficiency,branch_efficiency"
  "inst_executed,ipc,issue_slot_utilization"
  "flop_count_sp,flop_count_sp_special,inst_fp_32,inst_integer,inst_control"
  "single_precision_fu_utilization,special_fu_utilization,stall_exec_dependency"
)
failed=0
for b in gpu-baseline gpu-fastmath gpu-tiled; do
  f="$OUT/nvprof_metrics_$b.txt"
  {
    echo "# run as uid=$(id -u) ($(id -un)) on $(date -Iseconds)"
    echo "# driver $(grep -oP 'Kernel Module\s+\K[\d.]+' /proc/driver/nvidia/version 2>/dev/null), $("$NVPROF" --version | tail -1)"
  } > "$f"
  for g in "${METRIC_GROUPS[@]}"; do
    # 640x360, 1 frame: metric collection replays the kernel many times, so keep it small
    "$NVPROF" --metrics "$g" ./build/blackhole --bench --backend "$b" --res 640x360 --frames 1 --warmup 0 \
      >> "$f" 2>&1
  done
  echo "== $b"
  if grep -qE "Internal profiling error|No events/metrics were profiled|ERR_NVGPUCTRPERM" "$f"; then
    echo "  FAILED - see $f"
    grep -E "Error|ERR_" "$f" | sed 's/^==[0-9]*== //' | sort -u | sed 's/^/  /'
    failed=1
  else
    # metric rows: "1  name  description  min  max  avg"
    grep -E "^\s+1\s+[a-z_0-9]+" "$f" | awk '{printf "  %-34s %s\n", $2, $NF}'
  fi
done

if [ $failed -ne 0 ] && [ "$(id -u)" -eq 0 ]; then
  echo
  echo "nvprof could not read hardware counters even as root. On our GTX 1050 + driver 580 this is a"
  echo "known limitation (Internal profiling error 4211:27); the logs above are kept as evidence."
fi

# files were written as root -> give them back to the user who ran sudo
if [ -n "${SUDO_USER:-}" ]; then
  chown "$SUDO_USER:$(id -gn "$SUDO_USER")" "$OUT"/nvprof_metrics_*.txt
fi
exit $failed
