#!/bin/bash
# eval392.sh BUILD LABEL TAGS KLIST [extra tool args] -- (dad1, takes card0.lock per tool run) exl3v3_tool tensor on bench tensors
# (two-sided production args, ktquant's own signs) at the rates KLIST (one process a tensor, all rates; --warm off);
# outputs /data/w392/runs/LABEL/TAG/tool.kKLIST.{jsonl,err} (+ records r.*). Skips finished outputs (restartable).
set -u
BUILD=$1; LABEL=$2; TAGS=$3; K=$4; shift 4
X=/data/w392; P=/data/w381/pack
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
for T in ${TAGS//,/ }; do
  O=$X/runs/$LABEL/$T; mkdir -p $O
  [ -s $O/tool.k$K.jsonl ] && { echo "skip $LABEL $T $K"; continue; }
  read KEY HN SIG CD < <(python3 - "$T" <<'PY'
import json,sys
for t in json.load(open('/data/w390/bench-set.json'))['tensors']:
    if t['tag']==sys.argv[1]: print(t['key'],t['hname'],t['sigma_reg'],int(t['tile_cd']))
PY
)
  CDA=""; [ "$CD" = 1 ] && CDA="--tile-cd 3"
  flock /root/card0.lock $X/build-$BUILD/exl3v3_tool tensor --key $KEY --hname $HN --K $K --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
     --scaled-hessian --sigma $SIG --seed 0 --out $O/r $CDA "$@" > $O/tool.k$K.jsonl.part 2> $O/tool.k$K.err && mv $O/tool.k$K.jsonl.part $O/tool.k$K.jsonl
  echo "$LABEL $T K$K rc=$? $(grep -o '"quantize":[0-9.]*' $O/tool.k$K.jsonl | tr '\n' ' ')"
done
