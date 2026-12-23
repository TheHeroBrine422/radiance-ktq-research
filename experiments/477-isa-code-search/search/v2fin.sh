#!/bin/bash
# v2fin.sh NP: V = 2 at L20 after the first climb (x/c1_K2): exact climbs at K 2.5, 3, 1.5 from its programs, then 8-tile rings: 256 tiles (seed 5550) choose, 2,048 fresh tiles (seed 2490, the same as stack/bar.sh) confirm.
# Besides the best of all, the best of the two simplest forms is always confirmed: MAD24(U..)x2 (two multiplies of the state) and DOT8 > MAD24 x2.
cd /data/work/w490/search; NP=$1; X=./isearch_x; while [ ! -s x/c1_K2 ]; do sleep 5; done
pick() { grep -v "^#" $1 | awk -F'\t' -v m=$2 '!s[$3]++{print;if(++n>=m)exit}'; }
fam() { grep -v "^#" $1 | grep -E "$2" | head -$3; }
for K in 2 2.5 3 1.5; do
 [ -s x/c1_K$K ] || { (pick x/c1_K2 18; fam x/c1_K2 "	MAD24\(UCC\)>D4S?x2|	DOT8.*>MAD24.*x2" 12) | cut -f3,4 | awk '!s[$0]++' > x/c1i_K$K; $X xclimb K=$K L=20 np=$NP secs=600 seed=6103 < x/c1i_K$K > x/c1_K$K.part && mv x/c1_K$K.part x/c1_K$K; }
 (head -2 rg/chk; (grep -v "^#" x/c1_K$K | head -14; fam x/c1_K$K "	MAD24\(U|	MAD24\(C.*U.*\)>D4S?x2" 4; fam x/c1_K$K "	DOT8.*>MAD24.*x2" 4) | cut -f3,4 | awk '!s[$0]++') > rg/vin_K$K; $X ring K=$K L=20 np=$NP seed=5550 nt=256 self=1 cut=.015 out=rg/vsel_K$K < rg/vin_K$K
 python3 - $K <<'P'
import sys,math
K=sys.argv[1]; R={}; 
for l in open(f"rg/vsel_K{K}"):
    c=l.rstrip("\n").split("\t")
    if len(c)>8: R[(c[0],c[1])]=sum(map(float,c[8].split()))/len(c[8].split())
r=sorted((v,k) for k,v in R.items() if k[0] not in("mad","mad16")); out=[]
def take(t,n):
    q=0
    for v,k in r:
        if t(k[0]) and k not in out and q<n: out.append(k); q+=1
take(lambda n:True,3); take(lambda n:n.startswith("MAD24(") and n.count(">")==1,1); take(lambda n:n.startswith("DOT8") and "MAD24" in n,1)
open(f"rg/fin_in_K{K}","w").write("\n".join("\t".join(k) for k in out)+"\n")
P
 $X ring K=$K L=20 np=$NP seed=2490 nt=2048 fit=8 out=rg/fin_K$K < rg/fin_in_K$K; echo "FIN $K"; done; echo V2FINDONE
