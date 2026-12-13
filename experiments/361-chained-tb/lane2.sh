#!/bin/bash
# lane2.sh JOBS.txt OUTROOT NTHREADS -- "arm key K" lines; arm = "<n>" or "<n>s<seed offset>" (e.g. 1s1 = plain tail-biting, seed offset 1: the re-encode noise floor).
# The first lane to mkdir the job's lock runs it; outputs OUTROOT/n<arm>/ (restartable: finished tensors skipped).
J=$1; O=$2; T=$3; W=/data/work/w361
source $W/env361.sh; mkdir -p $O/locks
while read arm key K; do
  n=${arm%%s*}; so=0; [[ $arm == *s* ]] && so=${arm##*s}
  [ -e $O/n$arm/t-$key.safetensors ] && continue
  mkdir $O/locks/$arm-$key 2>/dev/null || continue
  echo "$(date +%T) start $arm $key K=$K" >> $O/lane.log
  CHAIN_N=$n OMP_NUM_THREADS=$T python3 $W/src/run361.py quant --keys $key -K $K --seed-offset $so --ckpt $MODEL --hess $HESS --hout $HOUT -o $O/n$arm --device cpu --save-wq --set quant.tile_cd.enable=false > $O/n$arm.$(echo $key | sed 's/.*layers.//').log 2>&1 \
    || echo "$(date +%T) FAILED $arm $key" >> $O/lane.log
  echo "$(date +%T) done $arm $key" >> $O/lane.log
done < $J
