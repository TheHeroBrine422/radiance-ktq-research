#!/bin/bash
# ctrlrun380.sh : the rounding-sensitivity controls (ctrl380.py, 6e-8 relative noise on the regularised weight) on writers (block order irrelevant) and, block order off, on attn_k.
W=/data/q27/w380; source $W/env380.sh; export ROCR_VISIBLE_DEVICES=0
A="--ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib --hout /data/q27/w210/hout/bn1920 --device 0 --seed-offset 0 --no-prof"
C="python $W/code/experiments/380-ktquant-equiv/ctrl380.py 6e-8 quant"
$C --keys model.language_model.layers.39.self_attn.o_proj -K 2.25,2,3.375,4 $A -o "$W/ours/ctrl/K{K}"
$C --keys model.language_model.layers.20.linear_attn.out_proj -K 2.625,2,3.375,4 $A -o "$W/ours/ctrl/K{K}"
$C --keys model.language_model.layers.10.mlp.down_proj -K 2.25,2,3.375,4 $A -o "$W/ours/ctrl/K{K}"
$C --keys model.language_model.layers.3.self_attn.k_proj -K 2,3.375,4 $A -o "$W/ours/ctrlnoblk/K{K}" --set quant.block_order.enable=false
echo CTRL DONE
