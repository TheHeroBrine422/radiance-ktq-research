#!/bin/bash
# drive463.sh ROUND... -- box2, TP2 cards 2,3 (caller holds the locks). ROUND = BUILD:SPEC:N (e.g. main:on:1). Each round starts one server, warms up,
# runs the speed cells, stops it. Restartable: rounds with res/BUILD-SPEC-N.done are skipped. Rows -> res/speed.jsonl.
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res; mkdir -p $R
for spec in "$@"; do
  IFS=: read B S N <<< "$spec"; TAG=$B-$S-$N
  [ -e $R/$TAG.done ] && continue
  $T/serve463.sh $B $TAG $S || continue
  while :; do echo "$(date +%T) load $(cut -d' ' -f1 /proc/loadavg) $(rocm-smi -d 0 1 --showpower --showgpuclocks 2>/dev/null | grep -E 'Power|sclk|mclk' | tr '\n' ' ')"; sleep 2; done > $R/$TAG.smi.log 2>&1 & SP=$!
  if [ $S = on ]; then CELLS=dec:1,dec:4,dec:8,pf:2048,pf:8192,pf:32768; else CELLS=dec:1,dec:8; fi
  if timeout 1200 python3 -I $T/bench463.py 8463 $TAG $R/warm.jsonl warm:1,warm:8 1 > $R/$TAG.bench.log 2>&1 &&
     timeout 1800 python3 -I $T/bench463.py 8463 $TAG $R/speed.jsonl $CELLS 3 >> $R/$TAG.bench.log 2>&1; then
    [ $S = on ] && [ $N = 1 ] && python3 -I $T/greedy463.py 8463 $R/$B.greedy.json >> $R/$TAG.bench.log 2>&1
    touch $R/$TAG.done
  else echo "FAILED $TAG"; fi
  kill $SP 2>/dev/null
  $T/stop463.sh $TAG
done
echo DRIVE_DONE
