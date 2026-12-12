#!/bin/bash
# pull3.sh (VM) -- fetch finished item-3 runs from box2 (/data/q27/w353/res3/TAG) into data/w353/gen/box2/TAG
R=/workspace/forks/radiance-ktq-research-w353; B2=/workspace/rad-local/workers/w353/b2.sh
for t in $($B2 'cd /data/q27/w353/res3 2>/dev/null && for d in */; do [ -e $d/DONE ] && echo ${d%/}; done'); do
  [ -s $R/data/w353/gen/box2/$t/meta.json ] && continue
  mkdir -p $R/data/w353/gen/box2/$t
  for f in gen-greedy.jsonl gen-sample.jsonl meta.json yaml; do $B2 "cat /data/q27/w353/res3/$t/$f" > $R/data/w353/gen/box2/$t/$f; done
done
