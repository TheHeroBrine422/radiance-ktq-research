#!/bin/bash
# w328 score328.sh NAME MODEL [GOLDEN] [EXTRA_YAML_LINES] -- one radiance --kld-ref read on dad1 (RX 9070 XT, flock /root/card0.lock), w308's score_dad1.sh settings
# (bf16 KV, max-model-len 16448, max-num-seqs 1, A8 as stored; the vram containers: embedding on the card) with the patched radiance 2.7.0 (sdk270p) and the ktq plugin home.
# MODEL may be a .rad container or a manifest. Out /data/w328/scores/NAME.json(.rows) (+ .progress / .progress.kl when PROGRESS=1).
set -u
NAME=$1 MODEL=$2 G=${3:-/data/w328/golden20} EXTRA=${4:-}
W=/data/w328; O=$W/scores; mkdir -p $O
RB=${RB:-$W/sdk270p/bin/radiance}; RH=${RH:-$W/home270}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
Y=$O/$NAME.yaml
cat > $Y <<YEOF
memory:
  host-headroom-mib: 4096
models:
  $NAME:
    model: $MODEL
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 16448
    max-num-seqs: 1
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
[ -n "${PROGRESS:-}" ] && echo "    kld-progress: $O/$NAME.progress" >> $Y
[ -n "$EXTRA" ] && printf '%b\n' "$EXTRA" >> $Y
t0=$(date +%s)
RADIANCE_HOME=$RH flock /root/card0.lock $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
