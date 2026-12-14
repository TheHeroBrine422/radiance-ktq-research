#!/bin/bash
# w375 q4: the DFlash2-on speed rows (16 GB card: ML 16448, 4 seqs, prefill 2k / 8k, 2 / 4 streams), interleaved A (mad, i8), B (i8, mad)
cd /data/w375
while pgrep -x q3.sh > /dev/null; do sleep 20; done
for p in A B; do for arm in $([ $p = A ] && echo mad i8 || echo i8 mad); do
  ML=16448 NSEQ=4 PF=2k,8k BATCHES=2,4 ./bench2.sh $arm-s7-on-$p /data/w375/rel/$arm-s7.rad on
done; done
echo Q4DONE
