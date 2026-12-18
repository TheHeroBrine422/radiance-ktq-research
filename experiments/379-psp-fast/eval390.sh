#!/bin/bash
# eval390.sh BUILD LABEL TAGS [K] [extra tool args] -- (dad1, takes card0.lock) run exl3v3_tool tensor on bench tensors (two-sided production
# args, ktquant's own signs) with env passed through (LQ_PSPEVAL etc.); outputs /data/w390/runs/LABEL/TAG/{tool.jsonl,tool.err,r.*}
set -u
BUILD=$1; LABEL=$2; TAGS=$3; KOVR=${4:-}; shift 4 || shift $#
X=/data/w390; P=/data/w381/pack
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
declare -A SK=([L3q]=2.25 [L3k]=2 [L7v]=2 [L39o]=2.25 [L10qkv]=2 [L10z]=2 [L20out]=2.625 [L10gate]=2.125 [L10up]=2.125 [L10down]=2.25 [L50down]=3 [L50gate]=2.625 [L35q]=2.5)
for T in ${TAGS//,/ }; do
  K=${KOVR:-${SK[$T]}}
  O=$X/runs/$LABEL/$T; mkdir -p $O
  [ -s $O/tool.k$K.jsonl ] && { echo "skip $T $K"; continue; }
  read KEY HN SIG CD < <(python3 - "$T" <<'PY'
import json,sys
for t in json.load(open('/data/w390/bench-set.json'))['tensors']:
    if t['tag']==sys.argv[1]: print(t['key'],t['hname'],t['sigma_reg'],int(t['tile_cd']))
PY
)
  CDA=""; [ "$CD" = 1 ] && CDA="--tile-cd 3"
  flock /root/card0.lock $X/build-$BUILD/exl3v3_tool tensor --key $KEY --hname $HN --K $K ${WARM---warm} --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
     --scaled-hessian --sigma $SIG --seed 0 --out $O/r $CDA "$@" > $O/tool.k$K.jsonl.part 2> $O/tool.k$K.err && mv $O/tool.k$K.jsonl.part $O/tool.k$K.jsonl
  echo "$T K$K rc=$? $(grep -o '"proxy_2s":[0-9.e+-]*' $O/tool.k$K.jsonl | head -1) $(grep -o '"viterbi":[0-9.]*' $O/tool.k$K.jsonl | head -1)"
done
