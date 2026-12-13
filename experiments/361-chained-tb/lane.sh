#!/bin/bash
# lane.sh JOBS.txt OUTROOT NTHREADS -- takes "n key K" lines (first lane to mkdir the lock wins), runs run361 at CHAIN_N=n, outputs OUTROOT/n<n>/ (restartable)
J=$1; O=$2; T=$3; W=/data/work/w361
source $W/env361.sh; mkdir -p $O/locks
while read n key K; do
  [ -e $O/n$n/t-$key.safetensors ] && continue
  mkdir $O/locks/$n-$key 2>/dev/null || continue
  echo "$(date +%T) start n=$n $key K=$K" >> $O/lane.log
  CHAIN_N=$n OMP_NUM_THREADS=$T python3 $W/src/run361.py quant --keys $key -K $K --ckpt $MODEL --hess $HESS --hout $HOUT -o $O/n$n --device cpu --save-wq --set quant.tile_cd.enable=false > $O/n$n.$(echo $key | sed 's/.*layers.//').log 2>&1 \
    || echo "$(date +%T) FAILED n=$n $key" >> $O/lane.log
  echo "$(date +%T) done n=$n $key" >> $O/lane.log
done < $J
