#!/bin/bash
# run381.sh [CARD]  -- the w381 bench on box2 under one card lock: (1) ktquant with #117 (default block order) vs ours-prod, (2) the same build with --block-order off vs
# the w380 ktq-signs baseline (the default-off path must reproduce c7c74eb's records: proxy ratio 1.0000, and the tool's records byte-identical when checked with cmp).
CARD=${1:-0}; V=/data/q27/w381
exec flock /data/q27/locks/card$CARD.lock bash -c "
echo START \$(date +%T); uptime
export HAVE_LOCK=1 CARD=$CARD
bash $V/code/experiments/381-ktquant-117/bench381.sh ktq --label w381-ktq-117 --ref ours-prod > $V/logs/bench-117.log 2>&1
echo done117 \$(date +%T)
KTQ_TOOL_ARGS='--block-order off' bash $V/code/experiments/381-ktquant-117/bench381.sh ktq --label w381-ktq-off --ref ktq-signs > $V/logs/bench-off.log 2>&1
echo doneoff \$(date +%T); uptime; echo END"
