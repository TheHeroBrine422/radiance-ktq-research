#!/bin/bash
# bench381.sh VARIANT [bench380.py run options]  --  w380's bench (bench.sh) against a ktquant build with the #117 port (w381).
#   KTQ_TOOL=<exl3v3_tool of the signs-patched build> (default /data/q27/w381/build/tool-signs/exl3v3_tool), KTQ_TOOL_ARGS="--block-order off" to switch it off.
# Runs ON box2 under the card lock. The comparison is printed against data/w380/baseline.json (default ref ours-prod for ktq).
#   bench381.sh ktq --label w381-ktq --ref ours-prod
set -eu
W=/data/q27/w380; V=/data/q27/w381; VARIANT=${1:?usage: bench381.sh ktq [options]}; shift
source $W/env380.sh
export KTQ_TOOL=${KTQ_TOOL:-$V/build/tool-signs/exl3v3_tool} W380_BENCHDIR=$V/bench
CARD=${CARD:-0}
RUN="env ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib python ${CODE381:-$V/code}/experiments/380-ktquant-equiv/bench380.py run $VARIANT --card $CARD"
# HAVE_LOCK=1: the caller already holds the card lock (run381.sh runs several benches under one lock)
if [ -n "${HAVE_LOCK:-}" ]; then exec $RUN "$@"; else exec flock /data/q27/locks/card$CARD.lock $RUN "$@"; fi
