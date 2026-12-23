#!/bin/bash
# bar.sh: mad / pkb / n8 at L20, 8-tile rings, 2,048 fresh tiles (seed 2490), four rates
cd /data/work/w490/search; while [ ! -s x/p2_K1.5 ]; do sleep 5; done; for K in 2 2.5 3 4; do ./isearch_r ring K=$K L=20 np=14 seed=2490 nt=2048 fit=8 out=rg/bar_K$K < rg/barin_K$K; done; echo BARDONE
