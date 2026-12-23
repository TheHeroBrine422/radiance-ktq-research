#!/bin/bash
# drv.sh (thor, <= 22 threads). Restartable: every finished file is skipped. Order (12-22 8:35 PM CT, w494 waits for the L20 constants): L20 at K 2.5, 2, 4 (constants, pick, paths, chain or not), the coverage of K 1 to 6 at L20, then L22 / L24.
cd /data/work/w490/paths; exec 9> drv.lock; flock -n 9 || exit 0; export NP=22
for K in 2.5 2 4; do ./climb.sh 22 L20:$K >> climb.log 2>&1; LS=20 python3 paths490.py $K >> paths.log 2>&1 || { echo "FAILED K $K" >> paths.log; exit 1; }; python3 one490.py $K >> one.log 2>&1 || echo "FAILED one $K" >> one.log; done; echo "L20 ALL DONE" >> paths.log
bash ../search/v2one.sh 22 > v2one.log 2>&1
./climb.sh 22 L20:1 L20:1.5 L20:5 L20:6 L20:1.75 >> climb.log 2>&1; [ -s cov.done ] || { python3 cov490.py >> cov.log 2>&1 && echo ok > cov.done || echo "FAILED cov" >> cov.log; }
TAG=x python3 paths490.py 3 >> paths.log 2>&1 || echo "FAILED x 3" >> paths.log
for K in 2.5 2 4; do ./climb.sh 22 $K >> climb.log 2>&1; python3 paths490.py $K >> paths.log 2>&1 || echo "FAILED K $K" >> paths.log; done; echo "PATHS ALL DONE" >> paths.log
