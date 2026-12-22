#!/bin/bash
# auto473.sh CARD -- after the encodes: container and reads of K 2.5, then K 4 (RULES.md's order), all on one card, its lock taken per read
W=/hero/q27/w473; C=$1; say() { echo "$(TZ=America/Chicago date +'%F %T CT') $*" >> $W/logs/events.log; }
for K in 2.5 4; do
  while [ $(ls $W/enc/stats-K$K/layer-*.jsonl 2>/dev/null | wc -l) -lt 40 ]; do [ -e $W/STOP ] && exit; sleep 20; done
  [ -e $W/rad/K$K.rad.done ] || { /data/q27/venv/bin/python $W/code/mkrad473.py $K > $W/logs/mkrad-$K.log 2>&1; say "container K$K rc=$?"; }
  [ -e $W/rad/K$K.rad.done ] || exit 1
done
for g in "on-0-0_0_0 on-0-0_0_0@2 on-0-0_0_0-j1 on-0-0_0_0-j2" "off-0-0_0_0 on-none-0_0_0 off-none-0_0_0" "on-0.5-0_0_0 on-1.0-0_0_0" "on-0-0_1_0 on-0-0_1.5_0 on-0-0_3_0 on-0--1_0_0 on-0-1_0_0 on-0-0_0_-1 on-0-0_0_1"; do
  for K in 2.5 4; do bash $W/code/read473.sh $C $K $g; done
done; say "auto: planned arms read"
