#!/bin/bash
# score346.sh NAME RAD GOLDEN STATE(f32|f16) CHUNK MAXLEN (dad1, card 0 behind /root/card0.lock) -- w346 item 1: one radiance --kld-ref read of a released container with
# `state-cache-dtype` STATE and prefill chunk CHUNK (max-num-batched-tokens; the GDN state is stored, and with f16 rounded, once per forward call = every CHUNK tokens).
# Stock radiance 2.7.0 + keptn ktq-2.7.0-r0.6.3 oot home (w332's SDK / home), bf16 KV, host-emb container (embedding in RAM), one sequence, as w308's score_dad1.sh.
# Out /data/w346/reads1/NAME.json(.rows) + NAME.log + NAME.yaml.
set -u
NAME=$1 RAD=$2 G=$3 ST=$4 CH=$5 ML=$6
W=/data/w346; O=$W/reads1; mkdir -p $O
SDK=/data/w332/sdk270; HOME_DIR=/data/w332/home-r063
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
Y=$O/$NAME.yaml
cat > $Y <<YEOF
memory:
  host-headroom-mib: 4096
models:
  $NAME:
    model: $RAD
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
RADIANCE_HOME=$HOME_DIR flock /root/card0.lock $SDK/bin/radiance --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
