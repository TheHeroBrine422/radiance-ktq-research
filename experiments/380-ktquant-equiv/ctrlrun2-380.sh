#!/bin/bash
# ctrlrun2-380.sh : calibrated rounding controls: the noise level = the measured rms difference of ours vs ktquant's regularised weight (cmpdump380: 3.6e-7 at K2.25, 1.2e-5 at K3.375 where g_scale differs).
W=/data/q27/w380; source $W/env380.sh; export ROCR_VISIBLE_DEVICES=0
A="--ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib --hout /data/q27/w210/hout/bn1920 --device 0 --seed-offset 0 --no-prof"
L=model.language_model.layers
python $W/code/experiments/380-ktquant-equiv/ctrl380.py 4e-7 quant --keys $L.39.self_attn.o_proj,$L.10.mlp.down_proj -K 2.25 $A -o "$W/ours/ctrl4e7/K{K}"
python $W/code/experiments/380-ktquant-equiv/ctrl380.py 1.2e-5 quant --keys $L.39.self_attn.o_proj,$L.10.mlp.down_proj,$L.20.linear_attn.out_proj -K 3.375 $A -o "$W/ours/ctrl12e6/K{K}"
echo CTRL2 DONE
