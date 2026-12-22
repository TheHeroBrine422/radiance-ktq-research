#!/bin/bash
# n8.sh NP: weight vectors of the dot8 (n8) and dot4 (d4) hashes by score 1: all of them at L16, 200-400k random ones at L20 / L24
cd /data/work/w490/search; mkdir -p n8
go() { [ -s $1 ] || { nice -n 3 ./isearch_climb n8 np=$NP top=5000 ${@:2} > $1.part && mv $1.part $1; }; }
NP=$1
for K in 4 3; do go n8/d4_L16_K$K L=16 K=$K dot=4 na=200; done
go n8/s1_L16_K3 L=16 K=3 na=200
for K in 2 3 4; do go n8/s1_L20_K$K L=20 K=$K na=200 nc=250000; done
for K in 4 3; do go n8/d4_L24_K$K L=24 K=$K dot=4 na=200 nc=250000; done
for K in 2 3 4; do go n8/s1_L24_K$K L=24 K=$K na=200 nc=250000; done
go n8/d4_L16_K2 L=16 K=2 dot=4 na=200; go n8/s1_L16_K4 L=16 K=4 na=200
echo N8DONE
