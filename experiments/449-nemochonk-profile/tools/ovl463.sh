#!/bin/bash
# ovl463.sh -- prefill cells with RADIANCE_NEMO_PREFILL_OVERLAP=0, ABBA over the two builds (draft on; caller holds the locks) -> res/ovl.jsonl
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res
export RADIANCE_NEMO_PREFILL_OVERLAP=0
for spec in main:1 merged:1 merged:2 main:2; do
  IFS=: read B N <<< "$spec"; TAG=$B-ovl0-$N
  [ -e $R/$TAG.done ] && continue
  $T/serve463.sh $B $TAG on || continue
  timeout 900 python3 -I $T/bench463.py 8463 $TAG $R/warm.jsonl warm:1 1 > $R/$TAG.bench.log 2>&1
  timeout 900 python3 -I $T/bench463.py 8463 $TAG $R/ovl.jsonl pf:2048,pf:8192,pf:32768 3 >> $R/$TAG.bench.log 2>&1 && touch $R/$TAG.done
  $T/stop463.sh $TAG
done
echo OVL_DONE
