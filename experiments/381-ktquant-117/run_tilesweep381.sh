#!/bin/bash
# run_tilesweep381.sh OUTDIR -- (dad1, idle card) tiles/s against the batch size (tiles a launch), ktq v11 vs ours v10, mirrored ktq / v10 / v10 / ktq. Holds the card lock.
O=${1:-/data/w381/tilesweep}; mkdir -p $O; R=2.5,4
TOOL=${TOOL:-/data/w381/build-mine/exl3v3_tool}
source /data/w299/env.sh
exec flock /root/card0.lock bash -c "
echo START \$(date +%T); uptime
for step in ktq:1 v10:1 v10:2 ktq:2; do
  v=\${step%%:*}; n=\${step##*:}
  for N in 64 128 320 512 1024 4096 16384; do
    if [ \$v = ktq ]; then $TOOL tiles --tiles \$N --rates $R --host 0 --device 0 --no-viterbi3 | sed \"s/^{/{\\\"N\\\":\$N,/\" >> $O/ktq\$n.jsonl 2>> $O/ktq\$n.err
    else python3 /data/w381/code/experiments/381-ktquant-117/tiletime381.py \$v $R \$N 7 >> $O/\$v\$n.jsonl 2>> $O/\$v\$n.err; fi
  done
  echo done \$step \$(date +%T)
done; echo END"
