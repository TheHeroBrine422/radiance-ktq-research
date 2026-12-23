#!/bin/bash
# drv2.sh (thor, <= 38 threads with side.sh running beside it; cores 0-1 stay free): unsigned n8 constants for w494 at L20, their coverage, then L24. Restartable.
cd /data/work/w490/paths; exec 8> drv2.lock; flock 8; n() { if pgrep -x side.sh > /dev/null; then echo 16; else echo 38; fi; }
for K in 2 4 3 2.5; do ./climbuu.sh $(n) 20 $K 36 1000 >> climb.log 2>&1; NP=$(n) python3 uu490.py 20 $K >> uu.log 2>&1 || echo "FAILED uu 20 $K" >> uu.log; done; echo "UU20 DONE" >> uu.log
NP=$(n) python3 uu490.py cover >> uu.log 2>&1 || echo "FAILED uu cover" >> uu.log
./climbuu.sh 38 20 2.5 120 1000 b 2601 >> climb.log 2>&1; ROUND=b NP=38 python3 uu490.py 20 2.5 >> uu.log 2>&1 || echo "FAILED uub 2.5" >> uu.log; echo "UU20B DONE" >> uu.log
for K in 4 3 2.5 2; do ./climbuu.sh $(n) 24 $K 12 350 >> climb.log 2>&1; NP=$(n) python3 uu490.py 24 $K >> uu.log 2>&1 || echo "FAILED uu 24 $K" >> uu.log; done; echo "UU24 DONE" >> uu.log
