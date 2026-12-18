#!/bin/bash
# run392.sh BUILD STAGE... -- (dad1) w392 card stages, each restartable (outputs .part -> rename, finished ones skipped):
#   selftest  exl3v3_tool psp (every default rate: K 1..7 incl. fractional masks) -> logs/selftest-BUILD.log
#   bc        psp=off / psp=on records of BUILD vs build-base (97f4277), L3k at K 1.5,2,2.5,5.5 -> logs/bc-BUILD.log
#   probe     timing probe L3k K 1.5 / 6: plain, exact psp, corridor
#   qual      quality bench (QTAGS, QK) plain / exact psp / corridor
set -u
cd /data/w392; mkdir -p logs
B=$1; shift
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
P=/data/w381/pack
for S in "$@"; do case $S in
selftest)
  L=logs/selftest-$B.log
  [ -s $L ] || { flock /root/card0.lock build-$B/exl3v3_tool psp > $L.part 2>&1; echo "rc=$?" >> $L.part; mv $L.part $L; }
  tail -n 2 $L;;
bc)
  L=logs/bc-$B.log; mkdir -p bc-$B
  if [ ! -s $L ]; then
    KEY=model.language_model.layers.3.self_attn.k_proj; HN=model.language_model.layers.3.input
    for v in "base build-base" "new build-$B"; do set -- $v
      for m in off psp; do A=""; [ $m = psp ] && A="--psp"
        flock /root/card0.lock $2/exl3v3_tool tensor --key $KEY --hname $HN --K 1.5,2,2.5,5.5 --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
          --scaled-hessian --sigma 0.005 --seed 0 --out bc-$B/$1-$m $A > bc-$B/$1-$m.jsonl 2> bc-$B/$1-$m.err
      done
    done
    { for m in off psp; do n=0; d=0; for f in bc-$B/base-$m.k*; do g=${f/base-/new-}; if cmp -s $f $g; then n=$((n+1)); else d=$((d+1)); echo "differs: $f"; fi; done; echo "$m: identical $n different $d"; done; } > $L.part
    mv $L.part $L
  fi
  cat $L;;
probe)
  bash code/eval392.sh $B plain L3k 1.5,6
  LQ_PSP_STATS=1 bash code/eval392.sh $B c512r2 L3k 1.5,6 --psp-mode 2
  bash code/eval392.sh $B psp L3k 1.5,6 --psp;;
qual)
  bash code/eval392.sh $B plain $QTAGS $QK
  LQ_PSP_STATS=1 bash code/eval392.sh $B c512r2 $QTAGS $QK --psp-mode 2
  bash code/eval392.sh $B psp $QTAGS $QK --psp;;
esac; done
echo "RUN392 $B $* DONE"
