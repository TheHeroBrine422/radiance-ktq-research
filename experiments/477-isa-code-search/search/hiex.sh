#!/bin/bash
# hiex.sh NP: K 8 at L16: exact K_eff of the best of the high-rate enumeration (150 a terminal, one a structure), 32 tiles, then the best 20 on 512 fresh ones
cd /data/work/w490/search; while ! grep -q V2FINDONE v2fin.log; do sleep 10; done; mkdir -p hi
for f in hi/L1_*.txt hi/L2_*.txt; do grep -v "^#" $f | sort -k2,2g | awk -F'\t' '!s[$3]++{print $3"\t"$4;if(++n>=150)exit}'; done > hi/ex.in
[ -s hi/ex1 ] || { ./isearch_x keff K=8 np=$1 nt=32 own=1 first=1030000 < hi/ex.in > hi/ex1.part && mv hi/ex1.part hi/ex1; }
grep -v "^#" hi/ex1 | sort -gr | head -20 | awk -F'\t' '{print $(NF-1)"\t"$NF}' > hi/ex2.in; ./isearch_x keff K=8 np=$1 nt=512 own=1 first=0 seed=777 < hi/ex2.in > hi/ex2; echo HIEXDONE
