#!/bin/bash
# q3.sh: the timing lines, as many as start within 6 min of a hold of the card (hold <= 10 min), until all are done
cd /hero/q27/w487/b
A="mad=v/mad.so mad2=v/mad.so pkb=v/pkb.so pkbm=v/pkbm.so"
B="mad=v/mad.so mad2=v/mad.so mad24=v/mad24.so mad16r8=v/mad16r.so:8 mad24r8=v/mad24r.so:8 mad24r4=v/mad24r.so:4 mad24r64=v/mad24r.so:64 mad20r4=v/mad20r.so:4 mad22r4=v/mad22r.so:4"
C="mad=v/mad.so mad2=v/mad.so mad24r8=v/mad24r.so:8 mad24d=v/mad24d.so:8 pkbpr4=v/pkbpr.so:4 pkbpmr4=v/pkbpmr.so:4 pkb24r8=v/pkb24r.so:8"
Cp="mad=v/mad.so mad2=v/mad.so mad24r8=v/mad24r.so:8 pkbpr4=v/pkbpr.so:4 pkbpmr4=v/pkbpmr.so:4 pkb24r8=v/pkb24r.so:8"
D="mad=v/mad.so mad2=v/mad.so mad20r4=v/mad20r.so:4 pkb=v/pkb.so pkbpr4=v/pkbpr.so:4"
T=1,4,8,16,32,128,512,2048; P=gemv,nt,i8,wdec8,prefill
run() { # out variants K paths T shapes reps
 [ -s $1 ] && return 0; left=$((T0 + ${HOLD:-590} - $(date +%s))); [ $left -lt 230 ] && return 1
 a=(); for s in $2; do a+=(--v "$s"); done; rm -f $1.part; { rocm-smi --showpower --showclocks --showmeminfo vram | grep -E "^GPU\[$((3-CARD))\].*(sclk|mclk|Power|Used)"; timeout $((left - 5)) env HIP_VISIBLE_DEVICES=$CARD v/bench time "${a[@]}" --K $3 --paths $4 --T $5 --shapes $6 --reps $7 --passes 4 --out $1.part; } > $1.log 2>&1 && mv $1.part $1; }
lines() { for r in 1 2; do while read g s; do
  run tA${g}_$r.jsonl "$A" 2,2.5,3,4 $P $T $s 60 && run tB${g}_$r.jsonl "$B" 2,2.5,3,4 $P $T $s 40 && run tC${g}_$r.jsonl "$C" 2,2.5,3,4 gemv,nt $T $s 40 && run tC${g}p_$r.jsonl "$Cp" 2,2.5,3,4 i8,wdec8,prefill $T $s 40 && run tD${g}_$r.jsonl "$D" 3.5,4.5,5 $P $T $s 40 || return 1
 done <<< "1 gate_up,down,qkv
2 gdn_qkv,gdn_z,attn_qg
3 attn_k,attn_o,moe1536"; done; echo TIMING_DONE > q3.done; }
if [ "$1" = held ]; then T0=$(date +%s); lines; exit 0; fi
for i in $(seq 40); do [ -f q3.done ] && break; flock /data/q27/locks/card$CARD.lock ./q3.sh held; echo "hold $i ended $(date +%T): $(ls t*.jsonl | wc -l) files"; sleep 3; done
