#!/bin/bash
# w296 s3.sh TAG "NAMES" ROUNDS -- remote: the fix against the base, interleaved, steady state (warm-up prefix): a8 at 1..128 rows,
# a8q at 1 row, INT8 VERIFY at 32..128 rows -> bench/{TAG,TAGq,TAGi}-NAME-K*-r*.txt
T=$1; NS=$2; R=${3:-2}; D=$(dirname "$0")
RATES=${RATES:-"0.5 1 1.5 2 2.25 2.5 3 3.25 3.5 4 4.25 4.5 5 5.5 6 6.5 7 7.5 8"}
for r in $(seq 1 $R); do
  bash $D/bench.sh $T $r "$NS" "$RATES" --m 16,16,1,2,4,8,16,32,64,128 --modes a8 --cold --reps 40
  bash $D/bench.sh ${T}q $r "$NS" "$RATES" --m 1,1,1 --modes a8q --cold --reps 60
  bash $D/bench.sh ${T}i $r "$NS" "$RATES" --m 64,32,64,128 --modes a8 --i8v 1 --cold --reps 40
done
echo S3 DONE $T
