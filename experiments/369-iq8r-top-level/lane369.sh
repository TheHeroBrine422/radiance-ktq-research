#!/bin/bash
# lane369.sh JOBS.txt OUTROOT THREADS -- takes "arm key" lines (the first lane to mkdir a job's lock runs it); outputs OUTROOT/<arm>/ (restartable:
# a job counts as done when its rowerr file exists; rerun a FAILED one by removing its lock dir). Arms tK = mad trellis at K, i8* = run369 int8 modes at K8.
J=$1; O=$2; T=$3
source /data/work/w361/env361.sh; export W361_SRC=/data/work/w361/src; W=/data/work/w369     # after env361 (it sets W)
mkdir -p $O/locks
while read arm key; do
  [ -e $O/$arm/wq/$key.rowerr.npz ] && continue
  mkdir $O/locks/$arm-$key 2>/dev/null || continue
  export I8_BITS=8
  case $arm in
    i[4-7]*) export I8_BITS=${arm:1:1}; a2=i8${arm:2} ;;
    *) a2=$arm ;;
  esac
  case $a2 in
    t*)     unset I8_MODE; K=${arm#t} ;;
    i8)     export I8_MODE=tensor; K=8 ;;
    i8col)  export I8_MODE=col; K=8 ;;
    i8g128) export I8_MODE=g128; K=8 ;;
    i8tmse) export I8_MODE=tmse; K=8 ;;
    i8ob128) export I8_MODE=ob128; K=8 ;;
  esac
  mkdir -p $O/$arm/logs
  echo "$(date +%T) start $arm $key K=$K" >> $O/lane.log
  OMP_NUM_THREADS=$T python3 $W/src/run369.py quant --keys $key -K $K --ckpt $MODEL --hess $HESS --hout $HOUT -o $O/$arm --device cpu --save-wq \
      --set quant.tile_cd.enable=false --set post.c9.enable=false > $O/$arm/logs/$(echo $key | sed 's/.*layers.//').log 2>&1 \
    && rm -f $O/$arm/wq/$key.safetensors && echo "$(date +%T) done $arm $key" >> $O/lane.log \
    || echo "$(date +%T) FAILED $arm $key" >> $O/lane.log
done < $J
