#!/bin/bash
# climbuu.sh NP L K RS IT [ROUND SEED]: constants of n8 with unsigned pieces and weights only (v_dot8_u32_u4), fast score -> c/UU<L>_K<K>.txt
cd /data/work/w490/paths; export PLAIN=1; NP=$1; L=$2; K=$3; o=c/UU${L}$6_K$K.txt; [ -s $o ] && exit 0
f="2,0,0,0,15,0,0,0/63,1,0,0,0,0,2,2,2,1234567,89abcdef,0/28,0,3,0,0,0,2,2,2,363525,0,2208ef92"
./isearch_p climb K=$K L=$L np=$NP rs=$4 it=$5 rd=3000 top=3 seed=${7:-$((L * 130))} < <(printf 'f\t%s\n' "$f"; [ $L -gt 20 ] && grep -h "/63,1,0" c/UU20_K$K.txt | sort -g | head -4) > $o.part && mv $o.part $o; echo "climbuu L $L K $K $(date +%H:%M)"
