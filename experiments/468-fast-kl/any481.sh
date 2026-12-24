#!/bin/bash
T=$1; S=$2; shift 2; W=/hero/q27/w481; cd $W; FILE=code/take481.sh
export PYTHONPATH=/data/w395/pylib:/data/w400/repo:$W/code KTQAR_VJP=/data/w400/vjp HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%FT%TZ) $*" >> $W/logs/take.log; }
for c in 0 1 2 3; do ( exec 9<>/data/q27/locks/card$c.lock; flock 9; mkdir $W/logs/$T.taken 2>/dev/null || exit
  say "card$c start $T $*"; t=$(date +%s); ROCR_VISIBLE_DEVICES=$c timeout $S "$@"; say "card$c end rc=$? $(( $(date +%s) - t )) s $T" ) & done; wait
