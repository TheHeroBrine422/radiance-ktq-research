#!/bin/bash
# evocmp.sh K SECS NP: evolution against random programs at equal CPU time (both up to 3 steps), then the same constant climb and the same exact K_eff on tiles neither has seen
cd /data/work/w490/search; mkdir -p evo; K=$1; X=./isearch_evo; k=${K%.*}
[ -s evo/seed$K ] || cat r1/L2_K${K}_F r1/L2_K${K}_E2 r1/L2_K${K}_C2 r1/L1s_K${K}_F 2>/dev/null | grep -v "^#" | awk -F"\t" '!s[$5]++' > evo/seed$K
for m in evo rnd; do for sd in 1 2; do o=evo/${m}_K${K}_s$sd
[ -s $o ] || { $X $m K=$K secs=$2 np=$3 seed=$sd top=300 < evo/seed$K > $o.part && mv $o.part $o; }
[ -s $o.cl ] || { $X climb K=$K it=400 rs=1 nx=6 np=$3 < $o > $o.cl.part && mv $o.cl.part $o.cl; }
[ -s $o.ex ] || { sort -g $o.cl | head -100 | $X keff K=$K nt=256 own=1 np=$3 first=1010000 > $o.ex.part && mv $o.ex.part $o.ex; }
[ -s $o.e2 ] || { grep -v "^#" $o.ex | head -12 | cut -f6,7 | $X keff K=$K nt=2048 own=1 np=$3 first=1012000 > $o.e2.part && mv $o.e2.part $o.e2; }
echo "$m K $K seed $sd: $(head -1 $o)"; grep -v "^#" $o.e2 | head -4 | cut -f1,2,4; done; done; echo EVODONE $K
