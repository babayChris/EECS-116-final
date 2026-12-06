#!/usr/bin/env bash
# Host sweep of native/imu_heading over local sets: bash scripts/heading_sweep.sh "P_V0=0.3" "P_V0=0.4 P_TURN=1" ...
# Prints mean unaligned ATE per set and the mean of per-set ratios to zero output.
cd "$(dirname "$0")/.."
PUBC=$(for f in $(cat work/public.list); do printf "%s@5:25 " $f; done)
declare -A SETS=( [s3]="work/data/s3/*.zip" [s3t]="work/data/s3test/*.zip" [agc]="work/data/agile_crop/*.zip" [x25]="work/data/agile_x25/*.zip" [pubc]="$PUBC" )
declare -A ZERO=( [s3]=2.241 [s3t]=2.227 [agc]=1.886 [x25]=4.715 [pubc]=3.320 )
for cfg in "$@"; do
  line="$(printf '%-34s' "$cfg")"; rs=0
  for s in s3 s3t agc x25 pubc; do
    D=(); for kv in $cfg; do D+=(-D "$kv"); done
    m=$(.venv-vio/bin/python scripts/host_native.py native/imu_heading "${D[@]}" --episodes ${SETS[$s]} --jobs 12 --quiet 2>/dev/null | grep -o "mean ATE [0-9.]*" | awk '{print $3}')
    line+=" $s $m"; rs=$(awk -v a="$rs" -v m="$m" -v z="${ZERO[$s]}" 'BEGIN{print a + m / z}')
  done
  echo "$line  ratio $(awk -v r="$rs" 'BEGIN{printf "%.3f", r / 5}')"
done
