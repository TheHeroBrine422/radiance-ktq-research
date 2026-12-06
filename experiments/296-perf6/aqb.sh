#!/bin/bash
# w296 aqb.sh TAG BUILD... -- remote: test_aq --bench (the decode band's producer sites back to back) for each build, interleaved,
# ROUNDS rounds (default 2), card $CARD (lock per command) -> bench/TAG-BUILD-rN.txt; KT=1: also under rocprofv3 --kernel-trace
# (kernel-only durations, bench/TAG-BUILD-kt.txt via aqkt.py).
. $(dirname "$0")/env.sh
T=$1; shift; mkdir -p $W/bench
R4=$SDK/share/radiance/kernels/libgeneric.so
for r in $(seq 1 ${ROUNDS:-2}); do for b in "$@"; do
  flock $LOCK $W/build-$b/plugins/ktqi/test_aq $W/build-$b/radiance_home/kernels/ktqi.so --bench ${REPS:-3000} > $W/bench/$T-$b-r$r.txt 2>&1
done; done
if [ "${KT:-0}" = 1 ]; then for b in "$@"; do
  rm -rf $W/bench/kt-$T-$b; flock $LOCK /opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d $W/bench/kt-$T-$b -o kt -- \
    $W/build-$b/plugins/ktqi/test_aq $W/build-$b/radiance_home/kernels/ktqi.so --bench 500 > /dev/null 2>&1
  python3 $W/aqkt.py $W/bench/kt-$T-$b > $W/bench/$T-$b-kt.txt
done; fi
for b in "$@"; do echo "== $b"; cat $W/bench/$T-$b-r*.txt | grep bench; [ -f $W/bench/$T-$b-kt.txt ] && cat $W/bench/$T-$b-kt.txt; done
