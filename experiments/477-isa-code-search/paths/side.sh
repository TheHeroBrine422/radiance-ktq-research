#!/bin/bash
# side.sh: K 2.5 beside drv2.sh, which later finds its files (22 threads, the ones cov490 had)
cd /data/work/w490/paths; ./climbuu.sh 22 20 2.5 36 1000 >> climb.log 2>&1; NP=22 python3 uu490.py 20 2.5 >> uu.log 2>&1 || echo "FAILED uu 20 2.5" >> uu.log
