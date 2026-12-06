#!/bin/bash
# w296 kt.sh TAG BUILD RATE "MS" SHAPES [BENCH ARGS] -- remote: rocprofv3 --kernel-trace of bench_twopass (a8q / a8 launches of the given
# shapes) -> prof/TAG/ (kernel durations vs the bench's per-launch time: in-kernel time against launch gaps)
. $(dirname "$0")/env.sh
TAG=$1 B=$2 K=$3 MS=$4 SH=$5; shift 5; cd $W; mkdir -p prof; rm -rf prof/$TAG
flock $LOCK rocprofv3 --kernel-trace --output-format csv -d prof/$TAG -o kt -- build-$B/plugins/ktqi/bench_twopass \
  build-$B/radiance_home/kernels/ktqi.so --rate $K --m $MS --shapes $SH --cold --reps 50 "$@" > prof/$TAG.log 2>&1; echo "KT rc=$? $TAG"
