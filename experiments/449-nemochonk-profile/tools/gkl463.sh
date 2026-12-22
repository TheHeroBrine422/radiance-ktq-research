#!/bin/bash
# gkl463.sh -- greedy A/A and A/B (draft on / off, a fresh server each) + KL with 16-token chunks (kl463.sh's reference). Caller holds the locks.
set -u
W=/hero/q27/w463; T=$W/tools; R=$W/res
for spec in main:on:a merged:on:a main:on:b merged:on:b main:off:a merged:off:a main:off:b merged:off:b; do
  IFS=: read B S N <<< "$spec"; TAG=g-$B-$S-$N
  [ -e $R/$TAG.json ] && continue
  $T/serve463.sh $B $TAG $S || continue
  python3 -I $T/greedy463.py 8463 $R/$TAG.json
  $T/stop463.sh $TAG
done
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs ROCR_VISIBLE_DEVICES=2,3 KTQI_MOE_H_A8=1
for B in main merged; do
  [ -e $R/kl16-$B.done ] && continue
  sed -e "s|kld-ref: .*|kld-ref: $R/kld-ref|" -e "s|kld-out: .*|kld-out: $R/kl16-$B.json|" -e "s|max-num-batched-tokens: .*|max-num-batched-tokens: 16|" $R/kl-aa.yaml > $R/kl16-$B.yaml
  RADIANCE_HOME=$W/home-$B timeout 1800 $W/sdk2120/bin/radiance --config $R/kl16-$B.yaml > $R/kl16-$B.log 2>&1 && touch $R/kl16-$B.done || echo FAILED kl16-$B
done
echo GKL_DONE
