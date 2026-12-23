#!/bin/bash
# v2.sh NP L K..: step 2: enumerate all two-step structures with one or two hashes for two weights, then constants: a short climb of the best 5,000, a long one of the best 400
cd /data/work/w490/search; mkdir -p v2; NP=$1; L=$2; shift 2; X=${X:-./isearch_v2}
r() { o=$1; shift; [ -s $o ] || { "$@" > $o.part && mv $o.part $o; }; }
for K in $*; do P=v2/L${L}_K${K}
r $P.enum $X v2enum np=$NP L=$L K=$K nd=48 nh=120 th=.05 top=40000; head -1 $P.enum
for f in x2 +-; do n=$([ $f = x2 ] && echo two || echo one); grep -v "^#" $P.enum | grep -F -- "$f	" | head -4000 > $P.$n.in
r $P.$n.A $X v2climb np=$NP L=$L K=$K it=400 rs=1 < $P.$n.in; r $P.$n.B $X v2climb np=$NP L=$L K=$K it=3000 rs=3 keep=1 < <(head -400 $P.$n.A); echo "K $K $n: $(head -1 $P.$n.B | cut -c1-90)"; done; done; echo V2DONE $L $*
