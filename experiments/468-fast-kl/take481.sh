#!/bin/bash
# take481.sh SECONDS CMD.. (box2): run CMD on the first card that is really free; w481 comes after every job that was running before it and ahead of w482's filler (user 12-22).
# A card counts as free when it stayed unlocked for 60 s, or in the 40 s pause the filler leaves after its own chunk (from second 15 on, so that anybody waiting on the lock goes first).
# QUEUE=<card>: wait in line on that card instead (short smoke tests only).  Stop: touch /hero/q27/w481/STOP
S=$1; shift; W=/hero/q27/w481; FL=/hero/q27/w482/logs/filler.log; declare -A since
export PYTHONPATH=/data/w395/pylib:/data/w400/repo:$W/code KTQAR_VJP=/data/w400/vjp HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%FT%TZ) $*" >> $W/logs/take.log; }
run() { local c=$1; shift; local t=$(date +%s); say "card$c start $*"; ROCR_VISIBLE_DEVICES=$c timeout $S "$@"; local rc=$?; say "card$c end rc=$rc $(( $(date +%s) - t )) s"; return $rc; }
if [ -n "$QUEUE" ]; then exec 9<>/data/q27/locks/card$QUEUE.lock; flock 9; run $QUEUE "$@"; exit; fi
while :; do
  [ -e $W/STOP ] && exit 9
  if [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 34 ] && [ $(df --output=avail -BG /hero | tail -n 1 | tr -dc 0-9) -ge 130 ]; then
    for c in 0 1 2 3; do
      exec 9<>/data/q27/locks/card$c.lock
      if flock -n 9; then
        now=$(date +%s); [ -n "${since[$c]}" ] || since[$c]=$now
        l=$(grep " c$c " $FL | tail -n 1); f=; case "$l" in *" rc="*) f=$(( now - $(date -d "${l%% *}" +%s) ));; esac
        if [ $(( now - since[$c] )) -ge 60 ] || { [ -n "$f" ] && [ $f -ge 15 ] && [ $f -le 39 ]; }; then run $c "$@"; exit; fi
      else since[$c]=; fi
      exec 9>&-
    done
  fi
  sleep 5
done
