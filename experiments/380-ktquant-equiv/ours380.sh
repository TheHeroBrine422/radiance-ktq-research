#!/bin/bash
# ours380.sh VARIANT : our production encoder (rxq quant, v3.toml, seed offset 0) on tensors380.txt at the shipped K + 2, 3.375, 4.
# VARIANT prod = settings as they are; noblk = --set quant.block_order.enable=false (ktquant has no #117 block order).
# One rxq process a tensor (as a queue job), outputs W/VARIANT/K{K}/. Run under the card lock.
V=$1; shift; W=/data/q27/w380; source $W/env380.sh   # optional TAGS: only those tensors
EXTRA=""; [ "$V" = noblk ] && EXTRA="--set quant.block_order.enable=false"
grep -v '^#' $W/code/experiments/380-ktquant-equiv/tensors380.txt | while read tag key sk; do
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "$tag"; then continue; fi
  Ks=$(python - "$sk" <<PY
import sys
s=[sys.argv[1],"2","3.375","4"]; out=[]
for v in s:
    v=("%g"%float(v))
    if v not in out: out.append(v)
print(",".join(out))
PY
)
  echo "== $tag $key K=$Ks"
  python -m rxq quant --keys $key -K $Ks --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib --hout /data/q27/w210/hout/bn1920 \
     -o "$W/ours/$V/K{K}" --device 0 --seed-offset 0 --save-wq $EXTRA || echo "FAILED $tag"
done
echo ALLDONE
