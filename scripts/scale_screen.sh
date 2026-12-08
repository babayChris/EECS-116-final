#!/usr/bin/env bash
# Broad host screen (rooms vs scaled scenes) of vio_ekf options on a base: BASE=work/k3e9_base.txt bash scripts/scale_screen.sh "P_A=1" ...
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=$(cat ${BASE:-work/k3e9_base.txt})
P=$(cat work/public.list | tr ' \n' ',,' | sed 's/,,*/,/g; s/,$//')
rooms="s3:work/data/s3/*.zip s3b:work/data/s3/*.zip@4:41 s3c:work/data/s3/*.zip@9:36 s3t:work/data/s3test/*.zip agc:work/data/agile_crop/*.zip pub:$P"
big="x3:work/data/s3/*.zip@0:45:3 x3b:work/data/s3/*.zip@4:41:2 x5:work/data/s3/*.zip@9:36:5 pub3:$(echo $P | sed 's/,/@0:60:3,/g')@0:60:3"
for cfg in "$@"; do
  line="[$cfg]"; rs=0; bs=0
  for s in $rooms $big; do
    n=${s%%:*}; g=${s#*:}; g=${g//,/ }
    r=$(.venv-vio/bin/python scripts/host_native.py native/vio_ekf $(for x in $D $cfg; do echo -n "-D $x "; done) --episodes $g --jobs ${JOBS:-16} --quiet 2>/dev/null | tail -1 | sed -E 's/.*mean ATE ([0-9.]+) .*/\1/')
    line="$line $n $r"
    case " $rooms " in *" $s "*) rs=$(awk "BEGIN{print $rs + $r}");; *) bs=$(awk "BEGIN{print $bs + $r}");; esac
  done
  printf "%s | rooms-sum %.2f big-sum %.2f\n" "$line" $rs $bs
done
