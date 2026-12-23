#!/bin/bash
# qe.sh CARD: the bit check, then two rounds of the inner-chain timings (E), then what is left of the first set; one hold of the card (<= 10 min) a step
cd /hero/q27/w487/c; export CARD=$1; L=/data/q27/locks/card$CARD.lock
V="mad=v/mad.so mad20=v/mad20.so mad20r=v/mad20r.so:8 mad20i8=v/mad20i8.so:8 mad20i4=v/mad20i4.so:4 mad20i2=v/mad20i2.so:2 n8=v/n8.so n8r=v/n8r.so:8 n8i8=v/n8i8.so:8 mad24i8=v/mad24i8.so:8"
until grep -q BUILD_DONE build.out; do sleep 5; done; grep FAIL build.out && { echo CHECKFAIL build > qe.done; exit; }
[ -s c1.log ] || ./chk.sh c1.log "$V" 2,2.5,3,4; grep -q ": PASS" c1.log || { echo CHECKFAIL > qe.done; exit; }
[ -s cneg.log ] || NEG=1 ./chk.sh cneg.log "mad20i8=v/mad20i8.so:8" 3
E="mad=v/mad.so mad2=v/mad.so mad20=v/mad20.so mad20r=v/mad20r.so:8 mad20i8=v/mad20i8.so:8 mad20i4=v/mad20i4.so:4 mad20i2=v/mad20i2.so:2 n8=v/n8.so n8r=v/n8r.so:8 n8i8=v/n8i8.so:8"
for r in 1 2; do for s in gate_up,down,qkv attn_k,attn_o,gdn_z; do o=tE_${s%%,*}_$r.jsonl; [ -s $o ] && continue; a=(); for x in $E; do a+=(--v "$x"); done; rm -f $o.part
 flock $L bash -c 'rocm-smi --showpower --showclocks --showmeminfo vram | grep -E "^GPU\[$((3-CARD))\].*(sclk|mclk|Power|Used)"; o=$1; shift; HIP_VISIBLE_DEVICES=$CARD timeout 580 v/bench time "$@" --out $o.part' x $o "${a[@]}" --K 2,2.5,3,4 --paths gemv,nt,i8,wdec8,prefill --T 1,4,8,16,28,128,512,2048 --shapes $s --reps 40 --passes 4 > $o.log 2>&1 && mv $o.part $o; done; done
echo "$(ls tE_*_?.jsonl | wc -l) of 4 TIMING_DONE" > qe.done
