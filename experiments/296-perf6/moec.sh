#!/bin/bash
# w296 moec.sh "BUILDS" ROUNDS COLD [RATES] -- remote: test_moe --bench --cold COLD (build-mc's binary: --cold N cycles N routings, so 1..16-token
# passes read experts the cache does not hold) on each build's ktqi.so, Gemma-4-26B-A4B TP1 and Qwen3.5 TP1 expert shapes at each --rate,
# tokens 1 / 4 / 8 / 16 / 64 / 2048, builds interleaved -> bench/moec<COLD>-BUILD-K<rate>-r<round>.txt
. $(dirname "$0")/env.sh
BS=$1; R=${2:-2}; C=${3:-32}; RATES=${4:-"2 3 4 4.5 5"}; mkdir -p $W/bench
for r in $(seq 1 $R); do for k in $RATES; do for b in $BS; do
  o=$W/bench/moec$C-$b-K$k-r$r.txt; [ -s $o ] && continue
  flock $LOCK $W/build-mc/plugins/ktqi/test_moe $W/build-$b/radiance_home/kernels/ktqi.so --bench --cold $C \
    --shapes "Gemma-4 26B-A4B TP1 (K4.0),Qwen3.5/Ornith TP1 (K4.0)" --tokens 1,4,8,16,64,2048 --rate $k > $o.part 2>&1 && mv $o.part $o
done; done; done
echo MOEC DONE $C
