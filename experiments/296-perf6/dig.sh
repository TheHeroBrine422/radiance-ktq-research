#!/bin/bash
# w296 dig.sh "NAMES" -- remote: bench_twopass output digests (FNV-1a of y after the last launch) per build at the rates the fix touches
# (sub-1: the GEMV's JOIN; KA 5..7 and K7: INT8 VERIFY's tiles; fractional KA 1..4: the load policy) and the integers, 9 shapes x
# a8 at 1..512 rows, a8q at 1 / 2 rows, INT8 VERIFY at 32 / 64 / 128 rows -> bench/{dig,digq,digi}-NAME-K*-r1.txt
NS=$1; D=$(dirname "$0")
RATES=${RATES:-"0.125 0.25 0.375 0.5 0.625 0.75 0.875 1 1.25 2 2.125 2.75 3 3.25 3.625 4 4.125 4.875 5 5.125 5.5 6 6.25 6.875 7 7.5 7.875 8"}
bash $D/bench.sh dig 1 "$NS" "$RATES" --m 1,2,4,8,16,32,64,128,512 --modes a8 --reps 3
bash $D/bench.sh digq 1 "$NS" "$RATES" --m 1,2 --modes a8q --reps 3
bash $D/bench.sh digi 1 "$NS" "$RATES" --m 32,64,128 --modes a8 --i8v 1 --reps 3
echo DIG DONE
