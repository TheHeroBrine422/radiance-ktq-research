#!/bin/bash
# seg343.sh (w343, lead 12-11) -- the 1,024-token segmentation check on one card ($CARD, via solo343.sh), shipped 2.50, in this order:
#   (a) diag343.py on calib docs 464 / 511: per-row KL at Q 1024 / 16384 and the layer outputs / carried states after 2,048 tokens as 1 vs 2 segments -> diag/
#   40-doc check: run343 read of 40 random calib qad-pool docs (4,096-16,000 tokens, seed 343, in/segchk-docs.json) at Q 1024 and Q 16384 (one segment a doc)
#   (c) radiance --kld-ref (the served runtime, full context, A8, bf16 KV) on the sub-golden of the 42 docs (gold/seg42) -> rad/seg42.json(.rows)
set -u
W=/data/q27/w343; C=$W/code/experiments/343-ftr-long-context; PY=/data/q27/venv/bin/python; Q=/data/q27; IN=$Q/w214; LV=$IN/lv/2.50
export PYTHONPATH=$IN/pylib-fla QAD_PIPELINE=$W/code/tools/pipeline TRITON_DEFAULT_FP_FUSION=1 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256 ROCR_VISIBLE_DEVICES=$CARD
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
COMMON="--model $Q/models/qwen38-27b-bf16 --level $LV/trunk --chunks @$IN/chunks214.txt --calib $Q/challenge/golden/calib --pools $IN/pools214.json --pool train214 --genmask $IN/genmask --head $LV/head --head-perm $LV/R16.npy --ab $LV/ab.safetensors --build-lock $Q/locks/trainbuild.lock --monitor 0 --compile-scales --compile-ew --a8-int8 --snap-at none --Q 1024"
[ -s $W/diag/diag.json ] || $PY $C/diag343.py $W/diag $COMMON > $W/logs/diag343.log 2>&1
R="$PY $C/run343.py"; SD="--sets calibQ --set-def calibQ=$Q/challenge/golden/calib@$W/in/segchk-docs.json --card $CARD"
$R read seg40-q1024 $SD --read-Q 1024
$R read seg40-q16384 $SD --read-Q 16384
# (c) radiance on the 42 docs
G=$W/gold/seg42
if [ ! -s $G/kld.json ]; then
  $PY $W/code/corpora/pickers/golden_pick.py $Q/challenge/golden/calib $Q/challenge/corpus/calib.jsonl $G.part $W/gold/seg42.jsonl $($PY -c "import json;print(' '.join(str(i) for i in json.load(open('$W/in/segchk42-docs.json'))))") && mv $G.part $G
fi
mkdir -p $W/rad; O=$W/rad/seg42
if [ ! -s $O.json ]; then
  cat > $O.yaml <<YEOF
memory:
  host-headroom-mib: 8192
models:
  seg42:
    model: $(readlink -f $Q/queue/rel/host-emb/qwen3.8-27b-exl3-v3-2.50bpw.rad)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 16448
    max-num-seqs: 1
    embedding-placement: ram
    kld-ref: $G
    kld-out: $O.json.part
YEOF
  LD_LIBRARY_PATH=/opt/rocm-10.1/lib:$Q/ffmpeg-libs RADIANCE_HOME=$Q/w206/install/share/radiance ROCR_VISIBLE_DEVICES=$CARD $Q/w206/install/bin/radiance --config $O.yaml > $O.log 2>&1
  [ -s $O.json.part ] && mv $O.json.part.rows $O.json.rows && mv $O.json.part $O.json
fi
$PY $C/segsum343.py > $W/seg343.txt 2>&1; cat $W/seg343.txt
exit 0
