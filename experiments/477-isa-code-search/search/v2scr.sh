#!/bin/bash
# v2scr.sh NP K..: exact screening of the V = 2 candidates at L20, 8-tile rings, 64 tiles (seed 5550); at most 2 programs a structure from the long climbs (B), 1 from the short ones (A)
cd /data/work/w490/search; NP=$1; shift; for K in $*; do P=v2/L20_K$K
cap() { grep -v "^#" $1 | awk -F'\t' -v c=$2 -v m=$3 '++s[$2]<=c&&!p[$3]++{print;if(++n>=m)exit}'; }
(head -2 rg/chk; [ $K = 2 ] && grep -v "^#" v2/cale2 | sort -gr | head -20 | cut -f4,5; for f in two one; do cap $P.$f.B 2 110; done; for f in two one; do cap $P.$f.A 1 110; done) > rg/scr_K$K.in
./isearch_r ring K=$K L=20 np=$NP nt=64 self=1 cut=.02 out=rg/scr_K$K < rg/scr_K$K.in; echo "SCRDONE $K $(wc -l < rg/scr_K$K)"; done
