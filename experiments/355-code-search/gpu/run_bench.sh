#!/bin/bash
# run_bench.sh OUT.jsonl [bench355 args...] -- one card, locked. dad1: flock /root/card0.lock; box2: the card's lock under
# /data/q27/locks (or the w323 scheduler). Never the iGPU: the binary refuses any device that is not gfx1201.
#   dad1:  HIP_VISIBLE_DEVICES=0 LOCK=/root/card0.lock ./run_bench.sh out.jsonl reps=50
#   box2:  HIP_VISIBLE_DEVICES=N LOCK=/data/q27/locks/cardN.lock ./run_bench.sh out.jsonl reps=50
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$1; shift
: ${LOCK:?set LOCK to the card lock}; : ${HIP_VISIBLE_DEVICES:?set HIP_VISIBLE_DEVICES}
flock "$LOCK" "$HERE/bench355" out="$OUT.part" "$@" && mv "$OUT.part" "$OUT"
