#!/bin/bash
# swj316.sh -- the swj level pass of the four gate / up arms (gate12, gate44, up12, up44): ONE rxq.swjfit pass over the four sources = the shipped level with the arm's tensor AND its pair partner replaced by the PLAIN re-encodes
# (runs/<arm>/rq/lv-plain, written by requant316.py's first pass), same settings as the release (--fused --no-cache --numerics bf16, the qad META of 725 docs / 927,611 tokens, grid 0.6:1.4:0.01).
# swjfit fits every layer's gate / up of a source (the teacher MLP inputs); the arm only takes its own layer's scales. Output swj/<arm>/scales/<key>.safetensors. Restartable (swjfit checkpoints).
set -eu
cd /data/q27/w316; source env316.sh; export PYTHONPATH=$CODE/tools/pipeline:$Q/w250/stage/exl3:$Q/w250/pylib; unset ROCR_VISIBLE_DEVICES; export HIP_VISIBLE_DEVICES=${CARD:?CARD}
mkdir -p swj
$PY -m rxq.swjfit $MODEL /data/q27/w316/meta/swj27-qad swj --src gate12=runs/gate12/rq/lv-plain:level --src gate44=runs/gate44/rq/lv-plain:level --src up12=runs/up12/rq/lv-plain:level --src up44=runs/up44/rq/lv-plain:level --scratch swj-scr --fused --no-cache --numerics bf16
[ -e swj/gate12/.done ] && [ -e swj/gate44/.done ] && [ -e swj/up12/.done ] && [ -e swj/up44/.done ] && touch swj/ALLDONE
echo SWJ316 DONE
