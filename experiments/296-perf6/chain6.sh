#!/bin/bash
# w296 chain6.sh -- box2 driver (restartable): home-fv rebuilt (the RAD_ISSUE_N fix), then FV-A3 TP1 on cards 3 / 2 in parallel (list-fv2A / list-fv2B; single-card locks while w305
# shares the cards), then FV-A3 TP2 (list-fvT), then the digests b6 vs h6 (card 3).
cd /data/q27/w296
bash mkhomeq.sh fv h6 > logs/mkhome-fv.log 2>&1
while pgrep -f "^bash runspeed.sh list-fv2A" > /dev/null; do sleep 10; done   # the stopped runner finishes its row
rm -f STOP-list-fv2A.txt STOP-list-fv2B.txt
bash runspeed.sh list-fv2A.txt > logs/fv2A.log 2>&1 &
bash runspeed.sh list-fv2B.txt > logs/fv2B.log 2>&1 &
wait
bash runspeed.sh list-fvT.txt > logs/fvT.log 2>&1
grep -q 'DIG DONE' logs/dig.log 2>/dev/null || CARD=3 bash dig.sh "b6 h6" > logs/dig.log 2>&1
echo CHAIN6 DONE
