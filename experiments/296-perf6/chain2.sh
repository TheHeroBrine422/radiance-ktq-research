#!/bin/bash
# w296 chain2.sh -- box2 queue after chain1 (restartable: runspeed skips finished rows): FV-A3 TP1 rows on cards 3 / 2 in parallel
# (list-fvA / list-fvB), then the head-split re-check on 2.6.0 (list-re: TP2 b6 vs h6 + TP1), then FV-A3 TP2 (list-fvT), digests b6 vs h6.
cd /data/q27/w296
while ! grep -q CHAIN1 logs/chain1.log 2>/dev/null; do sleep 30; done
bash runspeed.sh list-fvA.txt > logs/fvA.log 2>&1 &
bash runspeed.sh list-fvB.txt > logs/fvB.log 2>&1 &
wait
bash runspeed.sh list-re.txt > logs/re.log 2>&1
bash runspeed.sh list-fvT.txt > logs/fvT.log 2>&1
grep -q 'DIG DONE' logs/dig.log 2>/dev/null || CARD=3 bash dig.sh "b6 h6" > logs/dig.log 2>&1
echo CHAIN2 DONE
