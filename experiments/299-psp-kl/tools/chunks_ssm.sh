#!/bin/bash
# chunks_ssm.sh MODE OUTDIR FAMILY... -- the 48 linear-attention layers' tensors of FAMILY (in_proj_z | out_proj | in_proj_qkv), 12 layers a chunk, card lock per chunk, PAUSE-aware
MODE=$1 OUT=$2; shift 2
cd /data/w299 && . ./env.sh && mkdir -p logs
LAY=$(for L in $(seq 0 63); do [ $((L % 4)) = 3 ] || echo $L; done)
for F in "$@"; do
  set -- $LAY
  while [ $# -gt 0 ]; do
    c=""; for i in $(seq 1 12); do [ $# -gt 0 ] || break; c="$c,layers.$1.linear_attn.$F"; shift; done; c=${c#,}
    while [ -e /data/w299/PAUSE ]; do sleep 20; done
    flock /root/card0.lock python3 psp/run_arm.py $MODE $OUT --tsv ssm_K_2.50.tsv --inputs /data/w299/in2 --tensors "$c" >> logs/$MODE-ssm.log 2>&1 || echo "chunk failed: $c" >> logs/$MODE-ssm.log
  done
done
echo "CHUNKS DONE $MODE $*" >> logs/$MODE-ssm.log
