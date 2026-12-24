#!/bin/bash
# laneF.sh CARD (box2, detached): waits in line on one card for fresh481.sh (<= 25 min hold), then the CPU parts.  Marker: RESUME-W481 fresh
W=/hero/q27/w481; cd $W; export QUEUE=$1
for i in 1 2 3; do bash code/take481.sh 1500 bash code/fresh481.sh >> logs/fresh.log 2>&1; rc=$?; [ $rc = 7 ] && exit; [ $rc = 0 ] && break; done
nice python3 code/agg481.py store/B s/Bfresh aggBfresh.npz >> logs/agg.log 2>&1 && echo "$(date -u +%FT%TZ) RESUME-W481 fresh ALL DONE" >> logs/take.log || echo "$(date -u +%FT%TZ) RESUME-W481 fresh GAVE UP" >> logs/take.log
