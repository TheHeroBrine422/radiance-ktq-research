#!/bin/bash
# q1b.sh (box2, R9700, cards 3 / 2; made from q1.sh): cost table of the K 5.5-8 options against mad K4, 27B trunk shapes + head, cold weights.  3 rounds, arm order alternates, one card hold (< 4 min) a rate.
# arms: mad (b0 = keptn main; modes f16, a8 = int8 path in prefill, a8q = byte-sum GEMV on the producer's rows), cub (b1), i8 = stock int8 at 128 / 256 inputs a scale
cd /hero/q27/w485/t; export LD_LIBRARY_PATH=/opt/rocm-10.1/lib; O=$PWD/q1; mkdir -p $O; M=1,4,8,32,512,2048; MH=1,4,8; L=/data/q27/locks
SH=gate_up,down,attn_qg,attn_k,attn_o,gdn_qkv,gdn_z
arm() { o=$O/$r-$1-$2.txt; [ -e $o ] && return; case $1 in
  mad) ( timeout 200 ./b0/bench_twopass ./b0/ktqi.so --rate $2 --shapes $SH --m $M --modes f16,a8,a8q --reps 11 --cold; timeout 60 ./b0/bench_twopass ./b0/ktqi.so --rate $2 --shapes head --m $MH --modes f16,a8 --reps 11 --cold );;
  cub) ( timeout 200 ./b1/bench_twopass ./b1/ktqi.so --rate $2 --codebook cub --shapes $SH --m $M --modes f16 --reps 11 --cold; timeout 60 ./b1/bench_twopass ./b1/ktqi.so --rate $2 --codebook cub --shapes head --m $MH --modes f16 --reps 11 --cold );;
  i8) ( timeout 200 ./bench_i8 ./libr4d.so --group $2 --m $M --reps 11; timeout 60 ./bench_i8 ./libr4d.so --group $2 --m $MH --reps 11 --shapes head );;
 esac > $o.part 2>&1; mv $o.part $o; }
for r in 1 2 3; do
 while :; do for c in 2 3; do exec 9>$L/card$c.lock; flock -w 1200 9 && break 2; exec 9>&-; done; done; export ROCR_VISIBLE_DEVICES=$c; s0=$(date +%s)
 for k in 8 7 7.5 6 6.5 5.5; do rocm-smi --showclocks --showmaxpower > $O/smi-$r-$k.txt 2>&1
   A="mad:4 mad:$k cub:$k"; [ $k = 8 ] && A="$A i8:128 i8:256"; [ $((r%2)) = 0 ] && A=$(echo $A | tr ' ' '\n' | tac)
   for a in $A; do arm ${a%:*} ${a#*:}; done; done
 echo "r$r card $c hold $(( $(date +%s)-s0 )) s $(date -u +%T)" >> $O/holds.txt; exec 9>&-; sleep 2
done; echo ALLDONE >> $O/holds.txt
