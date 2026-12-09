#!/bin/bash
# swj323.sh OUTDIR NAME=LEVEL[:level] [NAME=LEVEL ..] (w323) -- one rxq.swjfit pass (the release settings: --fused --no-cache --numerics bf16, the qad META of 725 docs) over the listed
# sources: a gate / up FTR arm's plain level (requant323 first pass) or a whole re-encoded mix (item 1). Output OUTDIR/<NAME>/scales/<key>.safetensors. Restartable (swjfit checkpoints).
set -eu
OUT=$1; shift
cd /data/q27/w323; source env323.sh; export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib; unset ROCR_VISIBLE_DEVICES; export HIP_VISIBLE_DEVICES=${CARD:?CARD}
SRC=(); for s in "$@"; do SRC+=(--src "$s"); done
mkdir -p $OUT
$PY -m rxq.swjfit $MODEL /data/q27/w316/meta/swj27-qad $OUT "${SRC[@]}" --scratch $OUT-scr --fused --no-cache --numerics bf16
for s in "$@"; do n=${s%%=*}; [ -e $OUT/$n/.done ] || { echo "swj $n not done"; exit 1; }; done
rm -rf $OUT-scr; touch $OUT/ALLDONE; echo SWJ323 DONE
