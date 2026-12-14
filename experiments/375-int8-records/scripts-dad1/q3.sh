#!/bin/bash
# w375 q3: the speed pair (mkspeed), interleaved: pass A (mad, i8), pass B (i8, mad), DFlash2 off then on
cd /data/w375
while pgrep -x q2.sh > /dev/null || pgrep -x mk.sh > /dev/null; do sleep 20; done
./mkspeed.sh || exit 1
for p in A B; do for df in off on; do
  for arm in $([ $p = A ] && echo mad i8 || echo i8 mad); do ./bench.sh $arm-s7-$df-$p /data/w375/rel/$arm-s7.rad $df; done
done; done
echo Q3DONE
