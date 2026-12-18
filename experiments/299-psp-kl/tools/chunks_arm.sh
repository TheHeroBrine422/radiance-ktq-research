#!/bin/bash
# chunks_arm.sh MODE OUTDIR -- all 64 attention tensors in chunks (k / v, o, q x 4 layers a chunk), the card lock held per chunk only; /data/w299/PAUSE makes it wait
# before the next chunk (so a KL read can take the card). Restartable (run_arm.py skips finished tensors).
MODE=$1 OUT=$2
cd /data/w299 && . ./env.sh && mkdir -p logs
for T in "k_proj,v_proj" "o_proj" "q_proj.layers.3.,q_proj.layers.7." ; do :; done
CH=("k_proj,v_proj" "o_proj" "layers.3.self_attn.q_proj,layers.7.self_attn.q_proj,layers.11.self_attn.q_proj,layers.15.self_attn.q_proj"
    "layers.19.self_attn.q_proj,layers.23.self_attn.q_proj,layers.27.self_attn.q_proj,layers.31.self_attn.q_proj"
    "layers.35.self_attn.q_proj,layers.39.self_attn.q_proj,layers.43.self_attn.q_proj,layers.47.self_attn.q_proj"
    "layers.51.self_attn.q_proj,layers.55.self_attn.q_proj,layers.59.self_attn.q_proj,layers.63.self_attn.q_proj")
for c in "${CH[@]}"; do
  while [ -e /data/w299/PAUSE ]; do sleep 20; done
  flock /root/card0.lock python3 psp/run_arm.py $MODE $OUT --tensors "$c" >> logs/$MODE.log 2>&1 || echo "chunk failed: $c" >> logs/$MODE.log
done
echo "CHUNKS DONE $MODE" >> logs/$MODE.log
