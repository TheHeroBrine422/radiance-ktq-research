#!/bin/bash
# rcC.sh (colo, 14 threads): K 3 on the 12 real tensors, L20 rings of 8 tiles, mad / pkb / n8 (read plainly), after rcB
cd /data/work/w490/real; while ! grep -q RCRDONE rcB.log; do pgrep -x rcB.sh > /dev/null || { echo "rcB gone"; exit 1; }; sleep 5; done; cp iid3.json iid.json
source /data/work/w278/env.sh; export S2_TB=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; nice -n 2 python3 rc490r.py run 3 14 runs/C rcC.txt 12; echo RCCDONE
