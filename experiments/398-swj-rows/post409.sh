#!/bin/bash
# w409 (box2): after each calibration slice finishes (out/cal.<lo>-<hi>.done) convert its MLP-input rows to swj_acts files (/hero/q27/w409/acts),
# then ACTS.ok when all four slices are converted. Restartable (converter skips nothing, rewrites: cheap).
W=/hero/q27/w409; PY=/data/q27/venv/bin/python
ev() { echo "$(TZ=America/Chicago date +'%F %T CT') W409 $*" >> $W/events.log; }
for sl in 0:16 16:32 32:48 48:64; do
  tag=cal.${sl/:/-}
  until [ -e $W/out/$tag.done ]; do sleep 20; done
  $PY -I $W/rows2swjacts.py $W/out/cal $W/acts --layers $sl > $W/res/acts.${sl/:/-}.log 2>&1 && ev "acts $sl converted ($(wc -l < $W/res/acts.${sl/:/-}.log) files)" || { ev "acts $sl convert FAIL"; exit 1; }
done
n=$(ls $W/acts/*.safetensors | wc -l); [ $n = 64 ] && { touch $W/acts/ACTS.ok; ev "acts all 64 converted"; } || ev "acts count $n != 64"
