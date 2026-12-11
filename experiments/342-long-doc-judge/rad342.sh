#!/bin/bash
# rad342.sh NAME RAD CARD (box2) -- w342: radiance --kld-ref read of a released container on the LD-A sub-golden (/data/q27/pools342/ldA-sub/golden: the 29 half-A documents only), TP1, bf16 KV, one sequence, embedding ram,
# max-model-len 262144 (qscore.sh's JL / JT31 settings). The qad323 trainer read path cannot hold a 100k+ document on one 32 GB card (its student is 25.4 GiB of int8 weights, the KV buffer is 64 KiB / token):
# see the w342 report. Output /data/q27/w342/reads-rad/NAME.json(.rows) + NAME.log. Card lock blocking (lock order card -> ram); restartable (a finished NAME is skipped).
set -u
NAME=$1 RAD=$2 CARD=$3; Q=/data/q27; O=$Q/w342/reads-rad; mkdir -p $O
RB=$Q/w206/install/bin/radiance; RH=$Q/w206/install/share/radiance; RLIBS=/opt/rocm-10.1/lib:$Q/ffmpeg-libs; G=$Q/pools342/ldA-sub/golden
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
exec {fd}>$Q/locks/card$CARD.lock; flock $fd; exec {rf}>$Q/locks/ram.lock; flock -s $rf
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
    embedding-placement: ram
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
LD_LIBRARY_PATH="$RLIBS" RADIANCE_HOME=$RH env ROCR_VISIBLE_DEVICES=$CARD $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc"; exit $rc
