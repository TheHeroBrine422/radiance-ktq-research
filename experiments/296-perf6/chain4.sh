#!/bin/bash
# w296 chain4.sh -- box2 driver replacing chain2 / chain3's tails (restartable): after list-re (already running), FV-A3 TP2 (list-fvT), FV-A3
# TP1 on cards 3 / 2 in parallel (list-fv2A / list-fv2B), then the digests b6 vs h6 (card 3).
cd /data/q27/w296
while ! grep -q 'LIST DONE' logs/re.log 2>/dev/null; do sleep 30; done
bash runspeed.sh list-fvT.txt > logs/fvT.log 2>&1
bash runspeed.sh list-fv2A.txt > logs/fv2A.log 2>&1 &
bash runspeed.sh list-fv2B.txt > logs/fv2B.log 2>&1 &
wait
grep -q 'DIG DONE' logs/dig.log 2>/dev/null || CARD=3 bash dig.sh "b6 h6" > logs/dig.log 2>&1
echo CHAIN4 DONE
