#!/bin/bash
# speed380b.sh CARD : ours only, K order 4,2.5 (the second K of a process is the warm one: kernels, BLAS and allocator initialised), profiler off, for the warm K2.5 column.
CARD=$1; W=/data/q27/w380; source $W/env380.sh; export ROCR_VISIBLE_DEVICES=$CARD
L=model.language_model.layers
for spec in "attn_qg:$L.3.self_attn.q_proj" "attn_k:$L.3.self_attn.k_proj" "ssm_qkv:$L.10.linear_attn.in_proj_qkv" "ssm_z:$L.10.linear_attn.in_proj_z" "attn_output:$L.39.self_attn.o_proj" \
            "ssm_out:$L.20.linear_attn.out_proj" "ffn_gate:$L.10.mlp.gate_proj" "ffn_down:$L.10.mlp.down_proj"; do
  IFS=: read fam key <<< "$spec"
  python -m rxq quant --keys $key -K 4,2.5 --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib --hout /data/q27/w210/hout/bn1920 \
        -o "$W/speed/oursb/$fam.K{K}" --device 0 --seed-offset 0 --no-prof > $W/speed/oursb.$fam.log 2>&1
done
uptime > $W/speed/uptime-b.txt; echo SPEEDB DONE
