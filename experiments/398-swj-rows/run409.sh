#!/bin/bash
# w409 (box2): Qwen3.8-27B bf16 calibration with RADIANCE_CALIB_ROWS on two cards (TP2), radiance 2.10.1 + pr/calib-rows 844e15a9
# (/hero/q27/w387/b210). Usage:  run409.sh NAME CORPUS ROWS "LAYERS..."   (LAYERS: space-separated LO:HI slices, one full corpus pass each, "" = one pass over every layer)
# A slice keeps the rows of its layers in host RAM (~1.1 GB a layer at 16384 rows), hence the slices. Holds two card locks (gang: keeps every card that
# frees until two are ours) and ram.lock for the whole run; all slices write /hero/q27/w409/out/NAME (file names carry the layer), log res/NAME.<slice>.log,
# summary res/NAME.<slice>.res, events /hero/q27/w409/events.log.  Restartable: a slice with out/NAME.<slice>.done is skipped.
set -u
W=/hero/q27/w409; B=/hero/q27/w387/b210; L=/data/q27/locks; M=/data/q27/models/qwen38-27b-bf16
NAME=$1; CORPUS=$2; ROWS=$3; LAYERS=${4:-}
ev() { echo "$(TZ=America/Chicago date +'%F %T CT') W409 $*" >> $W/events.log; }
[ -e $W/out/$NAME.done ] && { ev "$NAME already done"; exit 0; }
export PATH=/opt/rocm/bin:/usr/local/bin:$PATH
fds=(10 11 12 13); t0=$SECONDS; got=(); 
for i in 0 1 2 3; do eval "exec ${fds[$i]}>$L/card$i.lock"; done
held=(0 0 0 0)
while :; do
  n=0
  for i in 0 1 2 3; do
    if [ ${held[$i]} = 0 ] && [ $n -lt 2 ] && flock -n ${fds[$i]}; then held[$i]=1; ev "$NAME got card $i after $((SECONDS-t0)) s"; fi
    n=$((n + held[$i]))
  done
  [ $n -ge 2 ] && break
  [ $((SECONDS-t0)) -gt 21600 ] && { ev "$NAME GIVE UP: no two cards after 6 h"; exit 1; }
  sleep 10
done
cards=""; for i in 0 1 2 3; do [ ${held[$i]} = 1 ] && cards="$cards${cards:+,}$i"; done
exec 9>$L/ram.lock; flock 9
# ROCR picks the cards; HIP then sees them as devices 0,1 (setting HIP_VISIBLE_DEVICES to the card numbers on top of ROCR made no device visible, w387)
export ROCR_VISIBLE_DEVICES=$cards HIP_VISIBLE_DEVICES=0,1 RADIANCE_HOME=$B/radiance_home RADIANCE_TRACE_ALLOC=0 LD_LIBRARY_PATH=/opt/rocm/lib ROCM_PATH=/opt/rocm
d=$W/out/$NAME; mkdir -p $d $W/res
for SL in ${LAYERS:-all}; do
  tag=$NAME.${SL/:/-}
  [ -e $W/out/$tag.done ] && { ev "$tag already done"; continue; }
  cat > $W/$tag.yaml <<YEOF
memory:
  host-headroom-mib: 4096
models:
  q:
    model: $M
    tp: 2
    kv-cache-dtype: bf16
    max-model-len: 49152
    max-num-seqs: 1
    max-num-batched-tokens: 2048
    num-speculative-tokens: 0
    calib-corpus: $CORPUS
    calib-dir: $d
YEOF
  [ $SL != all ] && echo "    calib-layers: \"$SL\"" >> $W/$tag.yaml
  ev "$tag start cards $cards rows $ROWS corpus $CORPUS"
  /usr/bin/time -v env RADIANCE_CALIB_ROWS=$ROWS RADIANCE_CALIB_ROWS_SEED=409 $B/bin/radiance --config $W/$tag.yaml > $W/res/$tag.log 2>&1; rc=$?
  if [ $rc = 0 ] && grep -q "calib: .* documents, .* tokens in" $W/res/$tag.log && ! grep -q "host backend" $W/res/$tag.log; then
    { grep -m1 "calib: .* documents, .* tokens in" $W/res/$tag.log; grep -E "Maximum resident|Elapsed" $W/res/$tag.log; echo "files=$(ls $d | wc -l) rows_files=$(ls $d | grep -c '^rows\.') du=$(du -sh $d | cut -f1) memavail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)kB"; } > $W/res/$tag.res
    ev "$tag OK: $(head -1 $W/res/$tag.res | cut -c1-120)"; touch $W/out/$tag.done
  else
    ev "$tag FAIL rc=$rc: $(grep -m1 -i 'error\|refus\|cannot\|out of memory' $W/res/$tag.log | cut -c1-200)"; exit 1
  fi
done
ev "$NAME all slices done"; touch $W/out/$NAME.done
