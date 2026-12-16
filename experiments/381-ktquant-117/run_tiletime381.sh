#!/bin/bash
# run_tiletime381.sh OUTDIR  -- (dad1, idle card) tile search tiles/s at keptn's rates, 1024 tiles, mirrored ktq / v10 / old / old / v10 / ktq. Holds the card lock throughout.
O=${1:-/data/w381/tiletime}; mkdir -p $O; R=1.5,2.5,2.75,3.5,3.75,5,6,6.25,7,7.5
TOOL=${TOOL:-/data/w381/build-mine/exl3v3_tool}
source /data/w299/env.sh
exec flock /root/card0.lock bash -c "
echo START \$(date +%T); uptime; rocm-smi --showuse | grep 'GPU\[0\]'
for step in ktq:1 v10:1 old:1 old:2 v10:2 ktq:2; do
  v=\${step%%:*}; n=\${step##*:}
  if [ \$v = ktq ]; then $TOOL tiles --tiles 1024 --rates $R --host 8 --device 0 > $O/ktq\$n.jsonl 2> $O/ktq\$n.err
  else python3 /data/w381/code/experiments/381-ktquant-117/tiletime381.py \$v $R 1024 7 > $O/\$v\$n.jsonl 2> $O/\$v\$n.err; fi
  echo done \$step \$(date +%T)
done; uptime; echo END"
