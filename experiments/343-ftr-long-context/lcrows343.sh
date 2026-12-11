#!/bin/bash
# lcrows343.sh NAME LEVEL (w343) -- per-row python read (window 1,024) of LC-A for one level on one card ($CARD via solo343.sh) -> /data/q27/w343/rows/NAME-lcA.npz
W=/data/q27/w343; C=$W/code/experiments/343-ftr-long-context; PY=/data/q27/venv/bin/python; Q=/data/q27; IN=$Q/w214; LV=$IN/lv/2.50
export PYTHONPATH=$IN/pylib-fla QAD_PIPELINE=$W/code/tools/pipeline TRITON_DEFAULT_FP_FUSION=1 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256 ROCR_VISIBLE_DEVICES=$CARD
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
mkdir -p $W/rows; O=$W/rows/$1-lcA.npz
[ -s $O ] && exit 0
$PY $C/rows343.py $O $Q/pools335/lc/golden $Q/w335/halves/lcA.json --model $Q/models/qwen38-27b-bf16 --level $2 --chunks @$IN/chunks214.txt --calib $Q/challenge/golden/calib --pools $IN/pools214.json --pool train214 --genmask $IN/genmask --head $LV/head --head-perm $LV/R16.npy --ab $LV/ab.safetensors --build-lock $Q/locks/trainbuild.lock --monitor 0 --compile-scales --compile-ew --a8-int8 --snap-at none --Q 1024 > $W/logs/rows-$1.log 2>&1
