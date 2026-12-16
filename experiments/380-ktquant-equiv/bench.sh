#!/bin/bash
# bench.sh VARIANT [options]  --  re-encode the w380 benchmark set (data/w380/bench-set.json: 13 27B linears x K {shipped, 2, 3.375, 4} = 48 encodes) with an encoder variant,
# score it with the fixed metrics (proxy_hin, proxy_2s, rel_err, encode_s: see bench380.py's docstring) and print the comparison with data/w380/baseline.json.
# Runs ON box2 (the Hessians, H_out, checkpoint and the ktquant build live there), under the card lock; ~12 min for rxq on the full set, ~4 min for ktq.
#   VARIANT  rxq       our production recipe (rxq quant, v3.toml, seed offset 0); change settings with --rxq-args "--set quant.refit=false ..." or by editing the code tree under CODE=...
#            ktq       ktquant exl3v3_tool with our torch sign draws          ktq-own   ktquant with its own signs
#   options  --label L  --tags L3q,L10down  --ks 2,4  --ref ours-prod|ours-noblk|ktq-signs|ktq-own  --rxq-args "..."  --card 0
# Baseline entries: ours-prod (production, #117 block order on), ours-noblk (block order off: the like-for-like of ktquant), ktq-signs, ktq-own. A quick screen:
#   bench.sh rxq --tags L39o,L10down,L3k --ks 2.25,4 --rxq-args "--set quant.refit=false" --ref ours-prod
# Examples of what to compare: a candidate that lowers proxy_hin AND proxy_2s geometric-mean ratio below 1.000 at equal encode_s is a real change (seed spread of the ratio ~0.1-0.4 %, see report).
# Env: CODE (code tree with tools/pipeline, default /data/q27/w380/code), CARD (default 0), W380_BASELINE / W380_BENCHSET (paths, default data/w380/ next to this repo, else /data/q27/w380/).
set -eu
W=/data/q27/w380; VARIANT=${1:?usage: bench.sh rxq|ktq|ktq-own [options]}; shift
source $W/env380.sh
[ -n "${CODE:-}" ] && export RXQ_RXM=$CODE PYTHONPATH=$CODE/tools/pipeline:${PYTHONPATH#*:}
CARD=${CARD:-0}
exec flock /data/q27/locks/card$CARD.lock env ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib python $W/code/experiments/380-ktquant-equiv/bench380.py run "$VARIANT" --card $CARD "$@"
