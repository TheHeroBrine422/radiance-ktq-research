#!/bin/bash
# conv409c.sh -- (dad1) CONTROL for conv409.sh: the same plugin and OFF's recipe unchanged (no swj_acts), the 64 gate_up weights forced to re-encode
# (--reuse OFF's container + --changed = every gate_proj / up_proj checkpoint tensor), so the arm differs from the swj level only by swj, and from OFF only by
# the plugin build + the run-to-run effect of a two-sided encode (w409's first comparison showed the swj level's gate_up codes are not byte-identical to OFF's).
set -u
X=/data/w409; D=$X/conv; OFF=/data/w382a/conv250; Q=/data/w382a/q27; mkdir -p $D
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib RADIANCE_HOME=$X/homep HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0
log() { echo "$(TZ=America/Chicago date +'%F %T CT') nswj: $*" >> $D/progress.log; }
for L in $(seq 0 63); do echo model.language_model.layers.$L.mlp.gate_proj.weight; echo model.language_model.layers.$L.mlp.up_proj.weight; done > $D/changed-gateup.txt
if [ ! -f $D/nswj.rad ]; then
  exec 9>/root/card0.lock; flock 9
  log "card lock taken"; t0=$(date +%s)
  /data/w366/sdk290/bin/rad-convert $Q/ckpt --gpus 0 --recipe $OFF/recipe-off.txt --set quantization_config.quant_method=ktq --no-error --reuse $OFF/off.rad --changed $D/changed-gateup.txt \
    -o $D/nswj.rad.part >> $D/nswj.conv.log 2>&1
  rc=$?; flock -u 9
  [ $rc = 0 ] || { log "FAIL rad-convert rc $rc"; exit 1; }
  mv $D/nswj.rad.part $D/nswj.rad; log "DONE rad-convert $(( ($(date +%s) - t0) / 60 )) min wall; $(grep -m1 -- '--reuse:' $D/nswj.conv.log | cut -c1-200)"
fi
python3 -I /data/w382a/code/rad2trunk382a.py $D/nswj.rad $X/lv/nswj --model $Q/ckpt --tools /data/w382a/code/tools > $D/r2t-nswj.out 2>&1 || { log "FAIL rad2trunk"; exit 1; }
log "trunk extracted: $(tail -1 $D/r2t-nswj.out)"; log "ALLDONE-nswj"; touch $D/ALLDONE-nswj
