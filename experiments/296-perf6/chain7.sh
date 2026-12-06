#!/bin/bash
# w296 chain7.sh -- box2 driver (restartable): after home-fv's rebuild (head input by copy, not an index gather), FV-A3 TP1 on cards 3 / 2
# in parallel (list-fv2A / list-fv2B: lp first, then the speed pairs), then FV-A3 TP2 (list-fvT), then the digests b6 vs h6 (card 3).
cd /data/q27/w296
while ! grep -q 'qwen35_ktq.so' logs/mkfv.log 2>/dev/null || ! grep -q 'home-fv' logs/mkfv.log; do sleep 10; done
grep -q BQ_RC=0 logs/mkfv.log || { echo "bq failed"; exit 1; }
rm -f STOP-list-fv2A.txt STOP-list-fv2B.txt
bash runspeed.sh list-fv2A.txt > logs/fv2A.log 2>&1 &
bash runspeed.sh list-fv2B.txt > logs/fv2B.log 2>&1 &
wait
bash runspeed.sh list-fvT.txt > logs/fvT.log 2>&1
grep -q 'DIG DONE' logs/dig.log 2>/dev/null || CARD=3 bash dig.sh "b6 h6" > logs/dig.log 2>&1
echo CHAIN7 DONE
