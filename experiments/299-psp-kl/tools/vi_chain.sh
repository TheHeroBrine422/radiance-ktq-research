#!/bin/bash
cd /data/w299 && . ./env.sh
flock /root/card0.lock python3 psp/run_arm.py vI jobs/vI --tensors "layers.7.self_attn.k_proj,layers.19.self_attn.v_proj,layers.63.self_attn.v_proj,layers.47.self_attn.k_proj,layers.7.self_attn.o_proj,layers.3.self_attn.q_proj" >> logs/vI.log 2>&1
python3 tools/splice_planes.py rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad /data/w299/cmp_vI.json jobs/vI --compare > logs/compare-vI.log 2>&1
echo "VI DONE" >> logs/vI.log
