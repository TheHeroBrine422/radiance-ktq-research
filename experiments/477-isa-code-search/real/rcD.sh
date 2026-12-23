#!/bin/bash
# rcD.sh (colo, 14 threads): K 4 on the 12 real tensors, L20 rings of 8 tiles: mad, pkb and n8 with the byte mask fc (what int8 kernels serve)
cd /data/work/w490/real; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python3 sc490.py 4 sc4.txt || { echo FAILED scale; exit 1; }
source /data/work/w278/env.sh; export S2_TB=1; nice -n 2 python3 rc490r.py run 4 14 runs/D rcD.txt 12; echo RCDDONE
