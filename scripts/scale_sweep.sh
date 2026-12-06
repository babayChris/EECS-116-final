#!/usr/bin/env bash
# Host screen of vio_ekf options on top of a base: BASE=work/k3e9_base.txt bash scripts/scale_sweep.sh "P_A=1" ...
cd "$(dirname "$0")/.."
D=$(cat ${BASE:-work/k3e9_base.txt})
sets=${SETS:-"s3:work/data/s3/*.zip x3:work/data/s3/*.zip@0:45:3 s3t:work/data/s3test/*.zip agc:work/data/agile_crop/*.zip"}
for cfg in "$@"; do
  line="[$cfg]"
  for s in $sets; do
    n=${s%%:*}; g=${s#*:}; g=${g//,/ }
    r=$(.venv-vio/bin/python scripts/host_native.py native/vio_ekf $(for x in $D $cfg; do echo -n "-D $x "; done) --episodes $g --jobs ${JOBS:-16} --quiet 2>/dev/null | tail -1)
    line="$line $n $(echo "$r" | sed -E 's/.*mean ATE ([0-9.]+)  median ([0-9.]+)  sim3 ([0-9.]+).*/\1 (s\3)/')"
  done
  echo "$line"
done
