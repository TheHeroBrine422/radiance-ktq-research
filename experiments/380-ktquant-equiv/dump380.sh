#!/bin/bash
# dump380.sh CARD TAG K : stage dump of one tensor at one K from both encoders (regularised weight, su, sv, g_scale to 17 digits):
# ours (oursdump380.py around rxq quant, seed offset 0) and ktquant (tool-dump with the signs patch + KTQ_DUMP_DIR). Output W/dump/<tag>.K<K>/{ours,ktq}/
CARD=$1; TAG=$2; K=$3; W=/data/q27/w380; source $W/env380.sh
read tag key sk < <(grep -E "^$TAG " $W/code/experiments/380-ktquant-equiv/tensors380.txt)
D=$W/dump/$TAG.K$K; mkdir -p $D/ours $D/ktq
export ROCR_VISIBLE_DEVICES=$CARD
python $W/code/experiments/380-ktquant-equiv/oursdump380.py $D/ours quant --keys $key -K $K --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib \
   --hout /data/q27/w210/hout/bn1920 -o $D/ours-out --device 0 --seed-offset 0 --no-prof > $D/ours.log 2>&1
# ktquant side: reuse ktq380.sh's option logic through the same command line
hname=$(python3 - $key <<PY
import sys; p=sys.argv[1].split('.'); l=int(p[3]); sfx=".".join(p[4:])
m={"self_attn.q_proj":"input","self_attn.k_proj":"input","self_attn.v_proj":"input","linear_attn.in_proj_qkv":"input","linear_attn.in_proj_z":"input","self_attn.o_proj":"self_attn.o_proj.input","linear_attn.out_proj":"linear_attn.out_proj.input","mlp.gate_proj":"post_attention.input","mlp.up_proj":"post_attention.input","mlp.down_proj":"mlp.down_proj.input"}
print(f"model.language_model.layers.{l}.{m[sfx]}")
PY
)
sig=0.025; case $key in *self_attn.q_proj|*self_attn.k_proj|*self_attn.v_proj|*in_proj_qkv|*in_proj_z) sig=0.005;; esac
cd=""; case $key in *self_attn.q_proj) cd="--tile-cd 3";; esac
KTQ_SIGNS_DIR=$W/signs/$TAG KTQ_DUMP_DIR=$D/ktq LD_LIBRARY_PATH=/opt/rocm/lib $W/build/tool-dump/exl3v3_tool tensor --key $key --hname $hname --K $K \
   --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib --hout /data/q27/w210/hout/bn1920 --scaled-hessian --sigma $sig $cd --seed 0 \
   > $D/ktq.jsonl 2> $D/ktq.err
echo done $TAG $K
