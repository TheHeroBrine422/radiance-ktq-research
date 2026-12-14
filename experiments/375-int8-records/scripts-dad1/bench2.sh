#!/bin/bash
# w375 bench2.sh TAG RAD DF(on|off) (bench.sh with env ML / NSEQ / PF / BATCHES: the DFlash2-on rows fit the 16 GB card at ML 16448, 4 seqs): one end-to-end speed row on dad1 card 0 (w286's bench61.py: prefill 2k / 8k / 32k, decode batch 1 at
# ctx 0 / 8k, 2 / 4 / 8 / 16 concurrent streams; 3 timed runs + 1 warm-up a unit; DF on = the container's DFlash2 drafter, off = none),
# stock radiance v2.9.0 + this branch's plugins (home), bf16 KV, embedding ram. -> bres/TAG.jsonl (+ .serve.log, .vram.txt)
set -u
W=/data/w375; t=$1; m=$2; df=$3; R=$W/bres; mkdir -p $R
[ -f $R/$t.done ] && { echo "$t done"; exit 0; }
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib
spec=""; [ "$df" = off ] && spec="    num-speculative-tokens: 0"
cat > $R/$t.yaml <<YEOF
memory:
  host-headroom-mib: 4096
server:
  host: 127.0.0.1
  port: 8375
models:
  q:
    model: $m
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: ${ML:-36864}
    max-num-seqs: ${NSEQ:-16}
    max-num-batched-tokens: 2048
    embedding-placement: ram
$spec
YEOF
exec 9>/root/card0.lock; flock 9
RADIANCE_HOME=$W/home HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 /data/w366/sdk290/bin/radiance --config $R/$t.yaml > $R/$t.serve.log 2>&1 &
sp=$!; ok=0
for i in $(seq 1 240); do kill -0 $sp 2>/dev/null || break; curl -sf http://127.0.0.1:8375/health > /dev/null 2>&1 && { ok=1; break; }; sleep 2; done
if [ $ok = 1 ]; then
  grep -m2 "static weights\|kv cache  " $R/$t.serve.log > $R/$t.vram.txt
  python3 -I $W/bench/bench61.py --port 8375 --prompts $W/bench/prompts --out $R/$t.jsonl --tag $t --server-log $R/$t.serve.log --model q \
    --pf ${PF:-2k,8k,32k} --dec1 0,8k --batches ${BATCHES:-2,4,8,16} --runs 3 --gen 256 --meta "{\"rad\":\"$(basename $m)\",\"df\":\"$df\"}" > $R/$t.log 2>&1 && touch $R/$t.done
fi
kill $sp 2>/dev/null; for i in $(seq 1 30); do kill -0 $sp 2>/dev/null || break; sleep 1; done; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
echo "bench $t ok=$ok done=$([ -f $R/$t.done ] && echo 1 || echo 0)"
