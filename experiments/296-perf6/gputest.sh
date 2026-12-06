#!/bin/bash
# w296 gputest.sh NAME -- remote: build-NAME's device tests alone under the card's lock: test_ks, test_aq (producer-stage oracle from the SDK's
# libgeneric.so, radiance 2.5.0), test_rerank (full), test_moe default and --mode i8 -> logs/gpu-NAME.log, one line each in logs/gpu-NAME.sum
. $(dirname "$0")/env.sh
N=$1; B=$W/build-$N/plugins/ktqi; SO=$W/build-$N/radiance_home/kernels/ktqi.so
R4=$SDK/share/radiance/kernels/libgeneric.so; [ -f $R4 ] || R4=$SDK/share/radiance/kernels/libr4d.so
: > $W/logs/gpu-$N.sum
for t in "test_ks $SO" "test_aq $SO $R4" "test_rerank $SO" "test_moe $SO" "test_moe $SO --mode i8"; do
  set -- $t; x=$1; shift
  flock $LOCK $B/$x "$@" >> $W/logs/gpu-$N.log 2>&1; rc=$?
  echo "$x $* rc=$rc last: $(tail -n 1 $W/logs/gpu-$N.log | cut -c1-120)" >> $W/logs/gpu-$N.sum
done
echo GPUTEST DONE $N >> $W/logs/gpu-$N.sum
