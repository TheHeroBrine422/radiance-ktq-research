#!/bin/bash
# conv409.sh -- (dad1, RX 9070 XT; takes /root/card0.lock itself, only while the card runs) the Qwen3.8-27B KTQ-V1 2.50 level through rad-convert + ktquant
# (keptn main 1b3c66a + PR #12 head c6af85c = psp option present, default off) = w382a's OFF recipe path with psp=off, PLUS swj_acts=/data/w409/acts
# (radiance's own rows of the calib fit pool, 16384 rows a layer) on the 64 ffn_gate_up lines. swj_max_k default 4.5 (every gate_up is at K <= 3.25).
# Every other line is byte-for-byte OFF's, and --reuse OFF's container copies those weights (same encoding / quantiser / options / shape), so the
# only changed weights are the 64 gate_up. Then the trunk is extracted into the read path's level layout (rad2trunk382a.py, as w382a).
# Restartable: rad-convert resumes from the journal; finished steps are skipped by their outputs.
set -u
X=/data/w409; D=$X/conv; OFF=/data/w382a/conv250; Q=/data/w382a/q27; mkdir -p $D $X/lv
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib RADIANCE_HOME=$X/homep HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
log() { echo "$(TZ=America/Chicago date +'%F %T CT') $*" >> $D/progress.log; }
until [ -e $X/acts/ACTS.ok ]; do sleep 30; done
log "acts ready: $(ls $X/acts/*.safetensors | wc -l) files, $(du -sh $X/acts | cut -f1)"
# the recipe: OFF's, with swj_acts on the gate_up lines only
awk -v a="$X/acts" '/^blk\.[0-9]+\.ffn_gate_up\.weight /{print $0 " swj_acts=" a; next}{print}' $OFF/recipe-off.txt > $D/recipe-swj.txt
diff <(grep -v ffn_gate_up $OFF/recipe-off.txt) <(grep -v ffn_gate_up $D/recipe-swj.txt) > /dev/null || { log "FAIL recipe differs outside gate_up"; exit 1; }
log "recipe: $(grep -c swj_acts= $D/recipe-swj.txt) swj lines of $(grep -vc '^#' $D/recipe-swj.txt)"
if [ ! -f $D/swj.rad ]; then
  exec 9>/root/card0.lock; flock 9
  log "card lock taken"
  t0=$(date +%s)
  /data/w366/sdk290/bin/rad-convert $Q/ckpt --gpus 0 --recipe $D/recipe-swj.txt --set quantization_config.quant_method=ktq --no-error --reuse $OFF/off.rad \
    -o $D/swj.rad.part >> $D/swj.conv.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    for i in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 10; done
    log "swj: $(grep -c '"proxy_err"' $D/swj.conv.log) weights quantised, $(grep -c '"swj_rows"' $D/swj.conv.log) with swj, elapsed $(( ($(date +%s) - t0) / 60 )) min"
  done
  wait $pid; rc=$?
  flock -u 9
  [ $rc = 0 ] || { log "FAIL rad-convert rc $rc (rerun: resumes from the journal)"; exit 1; }
  mv $D/swj.rad.part $D/swj.rad; log "DONE rad-convert $(( ($(date +%s) - t0) / 60 )) min wall"
fi
grep '"swj_rows"' $D/swj.conv.log > $D/swj-report.jsonl; log "swj report lines: $(wc -l < $D/swj-report.jsonl); $(grep -m1 -- '--reuse:' $D/swj.conv.log | cut -c1-200)"
if [ ! -e $X/lv/swj/trunk/.done ]; then
  python3 -I /data/w382a/code/rad2trunk382a.py $D/swj.rad $X/lv/swj --model $Q/ckpt --tools /data/w382a/code/tools > $D/r2t.out 2>&1 || { log "FAIL rad2trunk"; exit 1; }
  log "trunk extracted: $(tail -1 $D/r2t.out)"
fi
log "ALLDONE"; touch $D/ALLDONE
