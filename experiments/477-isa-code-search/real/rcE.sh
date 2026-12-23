#!/bin/bash
# rcE.sh (colo, 14 threads), after rcD: K 2 and 2.5 on the 12 real tensors with the unsigned n8 constants for w494; mad L16 again as the scale's anchor (must equal runs/B)
cd /data/work/w490/real; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; while pgrep -x rcD.sh > /dev/null; do sleep 5; done
for K in 2 2.5; do python3 sc490.py $K rcE.txt || { echo FAILED scale; exit 1; }; done
source /data/work/w278/env.sh; export S2_TB=1; nice -n 2 python3 rc490r.py run 2,2.5 14 runs/E rcE.txt 12; echo RCEDONE
