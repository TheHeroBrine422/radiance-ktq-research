#!/bin/bash
# refetch314.sh (colo) -- re-run the sources whose first fetch got 0 documents (the Hub's 429 rate limit with 8 parallel streams): 2 at a time, up to 5 attempts, 90 s apart
cd /data/xgap/w314
while [ ! -f logs/fetch-ALL.done ]; do sleep 10; done
for attempt in 1 2 3 4 5; do
  python3 -I - <<EOF > logs/zero.list
import json,glob
for f in sorted(glob.glob("cand/*.stats.json")):
    s=json.load(open(f))
    if s["docs"]==0: print(s["sid"])
EOF
  n=$(wc -l < logs/zero.list); echo "attempt $attempt: $n sources with 0 docs"
  [ "$n" = "0" ] && break
  for sid in $(cat logs/zero.list); do rm -f cand/$sid.stats.json cand/$sid.jsonl; done
  cat logs/zero.list | xargs -P 2 -I{} sh -c 'python3 -I code/src314.py {} --cap 400 > logs/fetch-{}.log 2>&1'
  sleep 90
done
echo done > logs/refetch314.done
