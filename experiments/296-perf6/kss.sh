#!/bin/bash
# w296 kss.sh BUILD -- remote: bench_twopass at 1 row (a8q: the producer's rows, the serving GEMV) and 8 rows (a8: nt_pass's decode
# form) with the K split forced to N slices (--ksplit N; 0 = the shipped rule), rates RATES, ROUNDS rounds, card $CARD
# -> bench/kss<N>-BUILD-K<rate>-r<round>.txt (a8q) and bench/kss8r<N>-... (a8 8 rows)
D=$(dirname "$0"); B=$1
for n in ${NS:-0 2 4 6 8 10 13 16 20 24}; do
  A=""; [ $n -gt 0 ] && A="--ksplit $n"
  bash $D/bench.sh kss$n ${ROUNDS:-2} "$B" "${RATES:-2 2.25 4}" --m 1 --modes a8q --cold --reps 200 $A
done
echo KSS DONE
