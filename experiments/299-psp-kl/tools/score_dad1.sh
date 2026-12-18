#!/bin/bash
# score_dad1.sh NAME RAD [GOLDEN] -- one radiance --kld-ref read on dad1 (RX 9070 XT, card lock /root/card0.lock), w292's settings (score.sh): bf16 KV, max-model-len 16448,
# max-num-seqs 1, A8 as stored, host-emb container (embedding in RAM); stock radiance 2.5.0 + the oot plugin home of w291's fin3 build. Out /data/w299/scores/NAME.json(.rows).
set -u
NAME=$1 RAD=$2 G=${3:-/data/w299/golden-jc228}
W=/data/w299; O=$W/scores; mkdir -p $O
RB=/data/w291/sdk250/bin/radiance; RH=/data/w291/home-fin3
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
Y=$O/$NAME.yaml
cat > $Y <<YEOF
memory:
  host-headroom-mib: 8192
models:
  $NAME:
    model: $RAD
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 16448
    max-num-seqs: 1
    embedding-placement: ram
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
t0=$(date +%s)
RADIANCE_HOME=$RH flock /root/card0.lock $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
