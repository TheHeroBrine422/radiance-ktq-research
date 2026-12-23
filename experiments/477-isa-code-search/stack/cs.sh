#!/bin/bash
# cs.sh K..: the confirmation read again with every code's scale from a parabola over all 2,048 test tiles (seed 2490): the 64-tile fits were off by up to 4 %
cd /data/work/w490/search; for K in $*; do ./isearch_r ring K=$K L=20 np=14 seed=2490 nt=2048 self=1 out=rg/cs_K$K < rg/csin_K$K; echo "CS $K"; done; echo CSDONE
