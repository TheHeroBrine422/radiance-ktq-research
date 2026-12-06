#!/bin/bash
# w296 moe.sh BUILD ROUNDS [MODE] -- remote: test_moe --bench (build-t's binary, which has --rate) on build-BUILD's ktqi.so of the Gemma-4-26B-A4B TP1 and Qwen3.5 TP1 expert shapes at each --rate (both
# projections), tokens 1 / 4 / 8 / 16 / 64 / 2048 -> bench/moe[MODE]-BUILD-K<rate>-r<round>.txt
. $(dirname "$0")/env.sh
B=$1; R=${2:-2}; MODE=${3:-}; mkdir -p $W/bench
RATES=${RATES:-"2 2.25 2.5 3 3.25 3.5 4 4.25 4.5 5 5.5 6"}
for r in $(seq 1 $R); do for k in $RATES; do
  o=$W/bench/moe$MODE-$B-K$k-r$r.txt; [ -s $o ] && continue
  flock $LOCK $W/build-t/plugins/ktqi/test_moe $W/build-$B/radiance_home/kernels/ktqi.so --bench ${MODE:+--mode $MODE} \
    --shapes "Gemma-4 26B-A4B TP1 (K4.0),Qwen3.5/Ornith TP1 (K4.0)" --tokens 1,4,8,16,64,2048 --rate $k > $o.part 2>&1 && mv $o.part $o
done; done
echo MOE DONE
