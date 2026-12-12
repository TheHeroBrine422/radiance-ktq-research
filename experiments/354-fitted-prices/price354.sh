#!/bin/bash
# price354.sh SIZE STEPS [TAG] [R0_STREAMED] (w354) -- one price354.py pass on the shipped SIZE level (w214/lv/SIZE/trunk), two cards (run through pair343.sh: ROCR_VISIBLE_DEVICES = both),
# --split-layers 32 --attn-gqa --V 1 --Q 8192 --cap 262144 (whole documents up to 256k, gradient window 8,192, state detached between windows), bf16-activation forward (as A2),
# the w214 plan (pool train214 + chunks214, seed 1000), STEPS plan steps from 0. Candidates: K-1/2 / K+1/2 (w354 encodes) on every step; the free ones (neighbour shipped
# sizes, bf16; the uniform w308 K2 / 2.5 / 3 only with UK="2 2.5 3" in the env: the 12-12 smoke's step with all six streamed candidates took 303 s) on a segment with probability min(1, rows / R0_STREAMED) (default 16384; K+-1/2: rows / 4096), weight 1 / p. OUT /data/q27/w354/price/SIZE[-TAG]. Restartable (price354.done; a killed pass reruns whole).
set -u
SIZE=$1 STEPS=$2 TAG=${3:-} R0B=${4:-16384}
Q=/data/q27; W=$Q/w354; C=$W/code/experiments/354-fitted-prices; IN=$Q/w214; LV=$IN/lv/$SIZE; U=$Q/w308/levels; CD=$W/cand
OUT=$W/price/$SIZE${TAG:+-$TAG}; mkdir -p $OUT
[ -e $OUT/price354.done ] && { echo "price $SIZE done"; exit 0; }
CANDS=()
for t in m p; do [ -e $CD/$SIZE$t/final/.done ] && CANDS+=(--cand "$t=$CD/$SIZE$t/final"); done
case $SIZE in
2.50) NB="2.00 3.00"; UK="${UK-}";;
3.00) NB="2.50 3.50"; UK="${UK-}";;
4.00) NB="3.50"; UK="${UK-}";;
*) echo "no candidate plan for $SIZE"; exit 2;;
esac
for s in $NB; do CANDS+=(--cand "s$s=$IN/lv/$s/trunk:$R0B"); done
for k in $UK; do CANDS+=(--cand "u$k=$U/K$k/final:$R0B"); done
CANDS+=(--cand "bf16=bf16:$R0B")
export PYTHONPATH=$IN/pylib-fla QAD_PIPELINE=$W/code/tools/pipeline TRITON_DEFAULT_FP_FUSION=1 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256 MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
echo "$(date '+%F %T') price354 $SIZE steps $STEPS cards ${ROCR_VISIBLE_DEVICES:-?} cands ${CANDS[*]}" >> $OUT/stdout.log
$Q/venv/bin/python $C/price354.py $OUT --model $Q/models/qwen38-27b-bf16 --level $LV/trunk --chunks @$IN/chunks214.txt --calib $Q/challenge/golden/calib \
  --pools $IN/pools214.json --pool train214 --genmask $IN/genmask --head $LV/head --head-perm $LV/R16.npy --ab $LV/ab.safetensors --build-lock $Q/locks/trainbuild.lock \
  --monitor 0 --snap-at none --budgets 2e6 --lr 1e-4 --V 1 --Q 8192 --cap 262144 --split-layers 32 --attn-gqa --state-card-gb 1 --seed 1000 \
  --gradnoise $STEPS --units $LV/map214.json "${CANDS[@]}" >> $OUT/stdout.log 2>&1 &
PID=$!
# RSS watch (lead 12-12: the first smoke reached 95 GB RSS): every 15 s the process' RSS split + MemAvailable to mem.log; kill below MemAvailable 22 GB or above RssAnon RSSMAX GB
RSSMAX=${RSSMAX:-50}
while kill -0 $PID 2>/dev/null; do
  st=$(awk '/^(VmRSS|RssAnon|RssFile|RssShmem):/ {printf "%s %.1f ", $1, $2/1048576}' /proc/$PID/status 2>/dev/null); ma=$(awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo)
  echo "$(date +%T) $st MemAvailable $ma" >> $OUT/mem.log
  an=$(awk '/^RssAnon:/ {printf "%d", $2/1048576}' /proc/$PID/status 2>/dev/null)
  if [ "${ma%.*}" -lt 22 ] || [ "${an:-0}" -gt $RSSMAX ]; then echo "$(date +%T) RSS WATCH: MemAvailable $ma GB / RssAnon $an GB -> kill" | tee -a $OUT/mem.log >> $OUT/stdout.log; kill $PID; sleep 10; kill -9 $PID 2>/dev/null; fi
  sleep 15
done
wait $PID || { echo "price354 $SIZE FAILED (see $OUT/stdout.log)"; exit 1; }
[ -e $OUT/price354.done ] && echo "price354 $SIZE done"
