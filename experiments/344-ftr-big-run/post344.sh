#!/bin/bash
# post344.sh [TAG=mt] (box2) -- w344: after a multi-turn stratum golden (/data/q27/pools344/TAG/golden) is recorded: verify (counts / mask / finiteness / spot check) + 13-gram audit against every judge group. CPU only (niced). Restartable.
set -e
TAG=${1:-mt}
PY=/data/q27/venv/bin/python; C=/data/q27/w344/code; cd /data/q27/w344; mkdir -p logs plan
[ -f /data/q27/pools344/$TAG/verify.json ] || nice -n 10 $PY -I $C/verify344.py $TAG --chat 6 > logs/verify-$TAG.log 2>&1
NAME=mt344; [ "$TAG" = mt ] || NAME=$TAG
[ -f plan/dedup-$TAG.json ] || nice -n 19 $PY -I $C/dedup344.py plan/dedup-$TAG.json $NAME=/data/q27/pools344/$TAG/golden > logs/dedup-$TAG.log 2>&1
touch /data/q27/w344/POST-$TAG.done
