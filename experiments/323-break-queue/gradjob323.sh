#!/bin/bash
# gradjob323.sh LV A B [STEPS] [TAG] [FROM] (w323, item 9) -- w308's gradjob308.sh (one A2 gradient pass, grad308.py, layers A..B over STEPS plan steps of the train214 plan from step FROM)
# on w308's UNIFORM level LV (K3 / K2: /data/q27/w308/levels/LV/final = the uniform trunk with swj + C9 applied; head / R16 / ab of the shipped 2.50, as w308's A1 reads).
# G files in /data/q27/w323/A2/LV[-TAG]/G-L<A>-<B>.safetensors. Under the scheduler's card lock (CARD). Restartable (.done).
set -u
PY=${PY:-/data/q27/venv/bin/python}
LVN=$1 A=$2 B=$3 STEPS=${4:-100} TAG=${5:-} FROM=${6:-0}
Q=/data/q27; W8=$Q/w308; CODE8=$W8/code; IN=$Q/w214; LV=$IN/lv/2.50; TR=$W8/levels/$LVN/final
OUT=$Q/w323/A2/$LVN${TAG:+-$TAG}; mkdir -p $OUT; L=$(printf "G-L%02d-%02d" $A $B)
[ -e $OUT/$L.done ] && { echo "$L done"; exit 0; }
[ -e $TR/q-L63.safetensors ] || { echo "no level $TR"; exit 1; }
RUN=$OUT/run-$L; mkdir -p $RUN
export PYTHONPATH=$IN/pylib-fla QAD_PIPELINE=$CODE8/tools/pipeline TRITON_DEFAULT_FP_FUSION=1 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256 MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864
unset ROCR_VISIBLE_DEVICES; export HIP_VISIBLE_DEVICES=${CARD:?CARD}
$PY $CODE8/experiments/308-psp-trunk/box2/grad308.py $RUN --model $Q/models/qwen38-27b-bf16 --level $TR --chunks @$IN/chunks214.txt --calib $Q/challenge/golden/calib \
  --pools $IN/pools214.json --pool train214 --genmask $IN/genmask --head $LV/head --head-perm $LV/R16.npy --ab $LV/ab.safetensors --build-lock $Q/w323/build.lock --monitor 0 \
  --snap-at none --budgets 2e6 --lr 1e-4 --V 12 --Q 1024 --seed 1000 --gradnoise $STEPS --gradnoise-from $FROM --train-layers $A-$B --g-out $OUT > $RUN/stdout.log 2>&1 || { echo "grad pass $L FAILED"; exit 1; }
[ -e $OUT/$L.done ] && echo "grad pass $L done"
