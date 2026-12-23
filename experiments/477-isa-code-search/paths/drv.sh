#!/bin/bash
# drv.sh (thor, <= 22 threads): rate by rate the constants, then pick and read; then the coverage run (cov490.py). Restartable: every finished file is skipped.
cd /data/work/w490/paths; exec 9> drv.lock; flock -n 9 || exit 0; export NP=22
for K in 3 2.5 2 4; do ./climb.sh 22 $K >> climb.log 2>&1; python3 paths490.py $K >> paths.log 2>&1 || { echo "FAILED K $K" >> paths.log; exit 1; }; python3 one490.py $K >> one.log 2>&1 || echo "FAILED one $K" >> one.log; done; TAG=x python3 paths490.py 3 >> paths.log 2>&1; echo "PATHS ALL DONE" >> paths.log
./climb.sh 22 L20:1 L20:1.5 L20:5 L20:6 L20:1.75 >> climb.log 2>&1; [ -s cov490.py ] && { python3 cov490.py >> cov.log 2>&1 || echo "FAILED cov" >> cov.log; }
