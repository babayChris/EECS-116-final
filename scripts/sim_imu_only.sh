#!/usr/bin/env bash
# IMU-only stage-3-like flights (scripts/sim_imu_only.py) with the agile autopilot patch applied while they run.
#   bash scripts/sim_imu_only.sh <out> <duration_s> "<scene>|<seed>" ...   (one job of 4 flights each, sequential)
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1; duration=$2; shift 2
patch="$PWD/scripts/stage3_autopilot.patch"
[ -z "${NOPATCH:-}" ] && git -C viobench apply "$patch"
[ -z "${NOPATCH:-}" ] && trap 'git -C viobench apply -R "$patch"' EXIT
source .venv-vio/bin/activate
export CPATH="${CPATH:+$CPATH:}/usr/include/minizip"
[ -f /usr/lib/libcblas.so.3 ] && export LD_PRELOAD=/usr/lib/libcblas.so.3
export CONTA_CACHE="${CONTA_CACHE:-$PWD/work/conta-cache}"
mkdir -p "$out"
for job in "$@"; do
  IFS='|' read -r scene seed <<<"$job"
  python scripts/sim_imu_only.py -o "$out" --scene "$scene" --episodes 4 --seed "$seed" --duration "$duration" \
      --spool "$PWD/work/spool-imu/$seed" 2>&1 | tee "$out/$scene-$seed.log" | grep -E "wrote|steps/s|Error|error" || true
done
