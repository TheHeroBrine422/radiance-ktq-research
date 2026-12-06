#!/bin/bash
# w296 bench.sh TAG ROUNDS "NAME1 NAME2 ..." "RATE1 RATE2 ..." [BENCH ARGS...] -- remote, under the card's lock per command: bench_twopass of
# each build's own ktqi.so, per rate, builds interleaved round robin ROUNDS times -> $W/bench/TAG-NAME-K<rate>-rROUND.txt (.part then renamed;
# finished files skipped). w286's bench.sh with the host's card (env.sh).
. $(dirname "$0")/env.sh
TAG=$1 R=$2 NS=$3 KS=$4; shift 4; mkdir -p $W/bench
for r in $(seq 1 $R); do for k in $KS; do for n in $NS; do
  o=$W/bench/$TAG-$n-K$k-r$r.txt; [ -s $o ] && continue
  [ -e $W/STOP-bench ] && exit 0
  flock $LOCK $W/build-$n/plugins/ktqi/bench_twopass $W/build-$n/radiance_home/kernels/ktqi.so --rate $k "$@" > $o.part 2>&1 && mv $o.part $o
done; done; done
echo "BENCH DONE $TAG"
