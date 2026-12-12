#!/bin/bash
# pull1.sh (VM) -- fetch finished item-1 reads from box2 (/data/q27/w353/reads/NAME.json + .rows), write the per-document sums to data/w353/reads/perdoc-NAME.json (+ NAME.json); rows stay in /tmp/w353rows (LD-A bands need them).
R=/workspace/forks/radiance-ktq-research-w353; B2=/workspace/rad-local/workers/w353/b2.sh; mkdir -p /tmp/w353rows $R/data/w353/reads
for n in $($B2 'cd /data/q27/w353/reads && ls *.json 2>/dev/null' | sed 's/\.json$//'); do
  [ -s $R/data/w353/reads/perdoc-$n.json ] && continue
  case $n in *lcA*) g=lcA;; *cxA*) g=cxA;; *ldA*) g=ldA;; *xcA*) g=xcA;; esac
  $B2 "cat /data/q27/w353/reads/$n.json" > $R/data/w353/reads/$n.json
  $B2 "cat /data/q27/w353/reads/$n.json.rows" > /tmp/w353rows/$n.rows
  python3 -I $R/experiments/353-gdn-f16-sizes/lib/perdoc346.py $R/data/w353/golden/$g /tmp/w353rows/$n.rows $R/data/w353/reads/perdoc-$n.json
done
