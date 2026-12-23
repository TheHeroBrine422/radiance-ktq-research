#!/bin/bash
# auto473.sh CARD -- the whole rest of 459 on one card (its lock per read): plumbing test on a fake level, then K 2.5 and K 4 containers after their encodes, the planned arms in RULES.md's order, the conditional ones, the tables. Restartable.
W=/hero/q27/w473; C=$1; PY=/data/q27/venv/bin/python; say() { echo "$(TZ=America/Chicago date +'%F %T CT') $*" >> $W/logs/events.log; }
nst() { ls $W/enc/stats-K$1/layer-*.jsonl 2>/dev/null | wc -l; }
free() { while [ $(df --output=avail -BG /hero | tail -n 1 | tr -dc 0-9) -lt $1 ]; do say "WAITS: /hero has less than $1 GB free"; sleep 900; done; }
an() { $PY $W/code/an473.py $W/kl/ref $W/reads $W/corpus/kl.meta.jsonl $W/reads/tables.md > $W/logs/an.log 2>&1 || say "tables FAILED (logs/an.log)"; }
if [ ! -e $W/t/plumbing.ok ]; then
  while [ ! -e $W/enc/stats-K4/layer-03.jsonl ] || [ ! -e $W/enc/stats-K4/layer-00.jsonl ]; do [ -e $W/STOP ] && exit; sleep 20; done
  free 190; export W473=$W/t; mkdir -p $W/t/logs $W/t/rad
  $PY $W/code/fake473.py > $W/logs/fake.log 2>&1 && $PY $W/code/mkrad473.py 2.5 > $W/logs/mkrad-fake.log 2>&1 && bash $W/code/read473.sh $C 2.5 on-0-0_0_0 off-0.5-1_1.5_-1
  if [ -e $W/t/reads/K2.5-on-0-0_0_0.ok ] && [ -e $W/t/reads/K2.5-off-0.5-1_1.5_-1.ok ]; then touch $W/t/plumbing.ok; say "PLUMBING OK"; rm -rf $W/t/rad $W/t/enc; else say "PLUMBING FAILED (logs/fake.log, logs/mkrad-fake.log, t/reads)"; exit 1; fi
  unset W473
fi
for K in 2.5 4; do
  while [ $(nst $K) -lt 40 ]; do [ -e $W/STOP ] && exit; sleep 20; done
  [ -e $W/rad/K$K.rad.done ] || { free 190; $PY $W/code/mkrad473.py $K > $W/logs/mkrad-$K.log 2>&1; say "container K$K rc=$?"; }
  [ -e $W/rad/K$K.rad.done ] || { say "container K$K FAILED"; exit 1; }
done
for g in "on-0-0_0_0 on-0-0_0_0@2 on-0-0_0_0-j1 on-0-0_0_0-j2" "off-0-0_0_0 on-none-0_0_0 off-none-0_0_0" "on-0.5-0_0_0 on-1.0-0_0_0" gate15 "on-0-0_1_0 on-0-0_1.5_0 on-0-0_3_0 on-0--1_0_0 on-0-1_0_0 on-0-0_0_-1 on-0-0_0_1" best; do
  for K in 2.5 4; do a=$g; case $g in gate15|best) a=$($PY $W/code/next473.py $K $g 2>> $W/logs/next.log);; esac; [ -n "$a" ] && bash $W/code/read473.sh $C $K $a; done; an
done
[ -e $W/STOP ] || say "AUTO DONE: $(ls $W/reads/*.ok | wc -l) reads, reads/tables.md"
