#!/bin/bash
# splice_score.sh NAME JOBDIR[,JOBDIR..] [GOLDEN] -- copy of the shipped container with the planes of the job dirs' tensors, one KL read, container removed afterwards
# (the job tensors of a partial arm are exactly those finished at splice time; the list is written to scores/NAME.keys)
cd /data/w299 && . ./env.sh
NAME=$1 JOBS=${2//,/ } G=${3:-/data/w299/golden-jc228}
B=rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad
mkdir -p rads scores
ls $(for j in $JOBS; do echo $j/t-*.safetensors; done) | sed 's#.*/t-##; s#.safetensors##' | sort > scores/$NAME.keys
python3 tools/splice_planes.py $B rads/$NAME.rad $JOBS > logs/splice-$NAME.log 2>&1 || exit 1
tools/score_dad1.sh $NAME /data/w299/rads/$NAME.rad $G
rm -f rads/$NAME.rad
