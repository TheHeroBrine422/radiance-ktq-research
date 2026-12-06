#!/bin/bash
# w296 ksn.sh BUILD -- remote: the narrow shapes' K split at the decode band: attn_k / v (1024 x 5120, TP1), their TP2 slice (512 x 5120),
# ssm_ab (128 x 5120), with the split forced to N slices (0 = the shipped rule), 1 row a8q (the serving GEMV) and 2 / 4 / 8 rows a8
# (nt_pass's decode form), rates RATES, ROUNDS rounds, card $CARD -> bench/ksn<N>-BUILD-K<rate>-r<round>.txt
D=$(dirname "$0"); B=$1
for n in ${NS:-0 4 5 6 8 10 13 20}; do
  A=""; [ $n -gt 0 ] && A="--ksplit $n"
  bash $D/bench.sh ksn$n ${ROUNDS:-3} "$B" "${RATES:-2 2.25 4}" --dims k1024:1024:5120,k512:512:5120,ab:128:5120 --m 1 --modes a8q --cold --reps 300 $A
  bash $D/bench.sh ksm$n ${ROUNDS:-3} "$B" "${RATES:-2 2.25 4}" --dims k1024:1024:5120,k512:512:5120,ab:128:5120 --m 2,4,8 --modes a8 --cold --reps 300 $A
done
echo KSN DONE
