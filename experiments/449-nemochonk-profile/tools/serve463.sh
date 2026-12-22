#!/bin/bash
# serve463.sh BUILD TAG SPEC(on|off) [EXTRA_YAML_LINES with | as newline] -- start the nemochonk-nano server (TP2 on box2 cards 2,3) in the background.
# The caller holds /data/q27/locks/card2.lock + card3.lock. Writes res/TAG.{yaml,serve.log,pid}; returns when /health answers (or 1 after 900 s).
# BUILD = home-BUILD under /hero/q27/w463 (RADIANCE_HOME), stock binary sdk2120/bin/radiance.
# Config = keptn's examples/nemochonk-nano-tp2-fast.yaml (tp-wire wht6, fp8 KV, spec 3 / draft-coupling on / adaptive depth) with max-model-len cut to 49152.
set -u
W=/hero/q27/w463; BUILD=$1 TAG=$2 SPEC=$3; EXTRA=${4:-}
R=$W/res; mkdir -p $R; PORT=${PORT:-8463}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
export RADIANCE_HOME=$W/home-$BUILD ROCR_VISIBLE_DEVICES=2,3 KTQI_MOE_H_A8=1
[ -d $RADIANCE_HOME ] || { echo "no $RADIANCE_HOME"; exit 2; }
SPECL="    num-speculative-tokens: 3"; [ "$SPEC" = off ] && SPECL="    num-speculative-tokens: 0"
EX=""; [ -n "$EXTRA" ] && EX=$(echo "$EXTRA" | tr '|' '\n' | sed 's/^/    /')
cat > $R/$TAG.yaml <<YEOF
memory:
  host-headroom-mib: 8192
server:
  host: "127.0.0.1"
  port: $PORT
  kernels: "${KERNELS:-libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub}"
models:
  nemo:
    model: $W/models/nemochonk-nano-95b/nemochonk-nano-95b-a7b-preview-ktq-v1-h385-g128-mtp2b-s98k.rad
    tp: 2
    p2p: on
    tp-wire: wht6
    placement: all_vram
    host-pool-mib: 0
    kv-cache-dtype: fp8
    state-cache-dtype: f32
    embedding-placement: ram
    vision-tower-placement: ram
    draft-expert-placement: auto
$SPECL
    draft-coupling: on
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-max: 4
    draft-depth-min: 1
    draft-depth-stop: 0.30
    draft-depth-load: on
    draft-suffix: on
    draft-suffix-max: 5
    draft-hybrid: off
    prefill-span: 8
    prefill-span-pass: step
    prefill-span-first: on
    prefill-tail-snapshot: off
    checkpoint-slots: 32
    checkpoint-dtype: bf16
    max-model-len: ${MAXLEN:-49152}
    max-num-seqs: 8
    max-num-batched-tokens: 4096
    temp: 1.0
    top-p: 1.0
    min-p: 0.005
    reasoning-effort: high
$EX
YEOF
[ "$SPEC" = off ] && sed -i '/^    draft-/d' $R/$TAG.yaml
RB=$W/sdk2120/bin/radiance
if [ -n "${WRAP:-}" ]; then $WRAP $RB --config $R/$TAG.yaml > $R/$TAG.serve.log 2>&1 &
else $RB --config $R/$TAG.yaml > $R/$TAG.serve.log 2>&1 & fi
echo $! > $R/$TAG.pid
for i in $(seq 1 450); do
  sleep 2
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { echo "$TAG up after $((i*2)) s"; exit 0; }
  kill -0 $(cat $R/$TAG.pid) 2>/dev/null || { echo "$TAG server died"; tail -20 $R/$TAG.serve.log; exit 1; }
done
echo "$TAG not up in 900 s"; exit 1
