#!/bin/bash
# rad353.sh NAME RAD GOLDEN STATE(f32|f16) CHUNK MAXLEN  (box2, run by w323's scheduler: CARD is in the environment and the scheduler already holds card$CARD.lock)
# -- w353: w346's rad346.sh generalised (golden, prefill chunk = max-num-batched-tokens, max-model-len as arguments). radiance --kld-ref of a released container (stock radiance 2.7.0 +
# keptn ktq-2.7.0-r0.6.3, TP1, bf16 KV, one sequence, embedding in RAM) with `state-cache-dtype` STATE. Out /data/q27/w353/reads/NAME.json(.rows) + NAME.log; restartable.
set -u
NAME=$1 RAD=$2 G=$3 ST=$4 CH=$5 ML=$6 CARD=${CARD:?}; Q=/data/q27; O=$Q/w353/reads; mkdir -p $O
RB=/hero/q27/w322/sdk270/bin/radiance; RH=$Q/w332/home-r063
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
    max-model-len: $ML
    max-num-seqs: 1
    max-num-batched-tokens: $CH
    state-cache-dtype: $ST
    embedding-placement: ram
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
t0=$(date +%s)
PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:$Q/ffmpeg-libs RADIANCE_HOME=$RH env ROCR_VISIBLE_DEVICES=$CARD HIP_VISIBLE_DEVICES=0 $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
