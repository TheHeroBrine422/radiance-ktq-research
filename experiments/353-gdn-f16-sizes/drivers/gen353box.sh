#!/bin/bash
# gen353box.sh TAG RAD STATE CHUNK (box2, w323 scheduler: CARD in env, card lock already held) -- w353 item 3: gen353.py on LC-A (20 chats, last assistant turn), V1 container RAD.
set -u
TAG=$1 RAD=$2 ST=$3 CH=$4 CARD=${CARD:?}; Q=/data/q27; W=$Q/w353
[ -e $W/res3/$TAG/DONE ] && { echo "$TAG done"; exit 0; }
exec {rf}>$Q/locks/ram.lock; flock -s $rf
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 30 ]; do sleep 60; done
exec python3 -I $W/code/gen353.py --file $RAD --tag $TAG --state $ST --chunk $CH --corpus $Q/w346/sub/lcA/corpus.jsonl --res $W/res3 --sdk /hero/q27/w322/sdk270 --home $Q/w332/home-r063 --card $CARD --port $((8353 + CARD))
