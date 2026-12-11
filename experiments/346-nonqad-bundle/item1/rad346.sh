#!/bin/bash
# rad346.sh NAME RAD STATE(f32|f16) (box2, run by w323's scheduler: CARD is in the environment and the scheduler already holds card$CARD.lock, so no card flock here)
# -- w346 item 1: w342's rad342.sh (but on the r0.6.3 build) (radiance --kld-ref of a released container on the LD-A sub-golden /data/q27/pools342/ldA-sub/golden, TP1, bf16 KV, one sequence, embedding ram,
# max-model-len 262144) with `state-cache-dtype` STATE. Out /data/q27/w346/reads/NAME.json(.rows) + NAME.log; restartable (a finished NAME is skipped).
set -u
NAME=$1 RAD=$2 ST=$3 CARD=${CARD:?}; Q=/data/q27; O=$Q/w346/reads; mkdir -p $O
RB=/hero/q27/w322/sdk270/bin/radiance; RH=$Q/w332/home-r063; G=$Q/pools342/ldA-sub/golden   # stock radiance 2.7.0 + keptn ktq-2.7.0-r0.6.3 (w332): the qwen35_ktq plugin serves state-cache-dtype f16, the legacy qwen35_exl3 refuses it
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
exec {rf}>$Q/locks/ram.lock; flock -s $rf
while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 30 ]; do sleep 60; done
Y=$O/$NAME.yaml
cat > $Y <<YEOF
memory:
  host-headroom-mib: 8192
models:
  $NAME:
    model: $(readlink -f $RAD)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 262144
    max-num-seqs: 1
    state-cache-dtype: $ST
    embedding-placement: ram
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:$Q/ffmpeg-libs RADIANCE_HOME=$RH env ROCR_VISIBLE_DEVICES=$CARD HIP_VISIBLE_DEVICES=0 $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc"; exit $rc
