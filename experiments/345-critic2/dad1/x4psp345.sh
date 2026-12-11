#!/bin/bash
# x4psp345.sh (dad1, /data/w345) -- w345 X4: re-splice w308's seed-1 trunks (S1 = plain seed-1 re-encode of all 400 trunk tensors, C-s1 = psp seed-1; the containers
# were deleted after #304's reads, the job tensors + swj scales are still on dad1) onto the shipped 2.50 host-emb container exactly as w315 / w308's drivers did
# (splice_planes.py + rxq.pairs check), then radiance --kld-ref reads (score_dad1.sh settings: TP1, bf16 KV, max-model-len 16448, A8 as stored, embedding in RAM)
# on the half-A sub-goldens F2-CX A / F2-XC A / LC-A (/data/w345/sub, golden_pick of box2's pools). Outputs /data/w345/scores/<arm>-<set>.json(.rows). A container is
# deleted once its three reads exist. Restartable; log /data/w345/logs/x4.log. LD-A (64k-205k docs) does not fit a 16 GB card: not read here.
cd /data/w308 && export PYTHONPATH=${PYTHONPATH:-} && . /data/w299/env.sh
set -u
export PYTHONPATH=/data/w308/psp:/data/w308/tools:$PYTHONPATH RXQ_CENSUS=/data/w299/code/tools/store/census.py
W=/data/w345; L=$W/logs/x4.log; mkdir -p $W/rads $W/scores $W/logs
BASE=/data/w299/rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad
say() { echo "$(date -u +%F' '%T) $*" >> $L; }
while [ ! -e $W/sub/XFER_DONE ]; do sleep 30; done
score() {   # NAME RAD GOLDEN  (w308's score_dad1.sh with outputs under /data/w345/scores)
  local NAME=$1 RAD=$2 G=$3 O=$W/scores RB=/data/w291/sdk250/bin/radiance RH=/data/w291/home-fin3
  [ -s $O/$NAME.json ] && return 0
  cat > $O/$NAME.yaml <<YEOF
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
  local t0=$(date +%s)
  ( export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
    RADIANCE_HOME=$RH flock /root/card0.lock $RB --config $O/$NAME.yaml > $O/$NAME.log 2>&1 )
  local rc=$?
  if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
  say "$NAME rc=$rc $(( $(date +%s) - t0 )) s"
}
say "x4 driver start"
for spec in S1:/data/w308/jobs/off-s1:/data/w308/swj/s1:record,suh,svh,suh.1 Cs1:/data/w308/jobs/psp-s1:/data/w308/swj/p1:record,suh,svh,suh.1; do
  IFS=: read name jobs swj planes <<< "$spec"
  rad=$W/rads/w345-$name.rad
  if [ -s $W/scores/$name-f2cxA.json ] && [ -s $W/scores/$name-f2xcA.json ] && [ -s $W/scores/$name-lcA.json ]; then say "$name read already"; continue; fi
  if [ ! -s $rad ]; then
    [ "$(df --output=avail -BG /data | tail -n 1 | tr -dc 0-9)" -lt 50 ] && { say "disk < 50 GB free: stop"; exit 1; }
    python3 /data/w308/tools/splice_planes.py $BASE $rad.part $jobs --swj $swj > $W/logs/splice-$name.log 2>&1 && mv $rad.part $rad || { say "splice $name FAILED"; exit 1; }
    K=$(ls $jobs | grep "^t-" | sed "s/^t-//; s/.safetensors$//" | paste -sd,)
    python3 -m rxq.pairs mixes $BASE $rad --arm $K --planes $planes > $W/scores/$name.pairs 2>&1; say "pairs $name: $(tail -n 1 $W/scores/$name.pairs | cut -c1-300)"
  fi
  for s in f2cxA f2xcA lcA; do score $name-$s $rad $W/sub/$s/golden; done
  [ -s $W/scores/$name-f2cxA.json ] && [ -s $W/scores/$name-f2xcA.json ] && [ -s $W/scores/$name-lcA.json ] && { rm -f $rad; say "$name: three reads done, container deleted"; }
done
for s in f2cxA f2xcA lcA; do score base-$s $BASE $W/sub/$s/golden; done
say "X4DONE"
