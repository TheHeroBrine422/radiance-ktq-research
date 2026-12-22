#!/bin/bash
# run485.sh (box2, cards 2 / 3 only, one hold a job, < 10 min) -- the 27B with single IQ8R / act f16 tensors: jc228 KL reads (cut to its first MAXDOC documents by nothing: the whole golden) and bench61 rows.
#   reads: base@main (keptn main's plugin) base I S A;  bench passes 1-3: base I A FF FA in alternating order
W=/hero/q27/w485; R=$W/res; mkdir -p $R; L=/data/q27/locks; G=/data/q27/queue/slices/golden-jc228; SDK=/hero/q27/w463/sdk2120; B=/data/q27/queue/rel/host-emb/qwen3.8-27b-exl3-v3-2.50bpw.rad
export PATH=/opt/rocm-10.1/bin:/usr/local/bin:/usr/bin:/bin LD_LIBRARY_PATH=/opt/rocm-10.1/lib:/data/q27/ffmpeg-libs; ulimit -n 65536
if [ ! -d $W/home ]; then cp -rs /hero/q27/w463/home-main $W/home.p; for f in kernels/ktqi.so architectures/qwen35_ktq.so; do rm $W/home.p/$f; done; cp $W/b1/radiance_home/kernels/ktqi.so $W/home.p/kernels/; cp $W/bq/radiance_home/architectures/qwen35_ktq.so $W/home.p/architectures/; mv $W/home.p $W/home; fi
rad() { case $1 in base|main) echo $B;; *) echo $W/mix/$1.rad;; esac; }; home() { [ $1 = main ] && echo /hero/q27/w463/home-main || echo $W/home; }
cardrun() { while :; do for c in 3 2; do exec 8>$L/card$c.lock; if flock -w 1200 8; then CARD=$c; [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 30 ] && { s=$(date +%s); "$@"; echo "$* card $c rc $? hold $(( $(date +%s)-s )) s $(date -u +%T)" >> $R/holds.txt; exec 8>&-; return; }; fi; exec 8>&-; done; sleep 5; done; }
read1() { o=$R/kl-$1; cat > $o.yaml <<Y
memory:
  host-headroom-mib: 8192
models:
  q:
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 16448
    model: $(readlink -f $(rad $1))
    max-num-seqs: 1
    embedding-placement: ram
    kld-ref: $G
    kld-out: $o.json.part
Y
  RADIANCE_HOME=$(home $1) ROCR_VISIBLE_DEVICES=$CARD timeout 1100 $SDK/bin/radiance --config $o.yaml > $o.log 2>&1 && mv $o.json.part.rows $o.json.rows && mv $o.json.part $o.json; }
bench1() { t=$1-$2; [ -f $R/b-$t.done ] && return; port=$((8475+CARD)); cat > $R/b-$t.yaml <<Y
memory:
  host-headroom-mib: 8192
server:
  host: 127.0.0.1
  port: $port
models:
  q:
    model: $(readlink -f $(rad $1))
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 24576
    max-num-seqs: 8
    max-num-batched-tokens: 2048
    embedding-placement: ram
    num-speculative-tokens: 0
Y
  RADIANCE_HOME=$(home $1) ROCR_VISIBLE_DEVICES=$CARD $SDK/bin/radiance --config $R/b-$t.yaml > $R/b-$t.serve.log 2>&1 8>&- & sp=$!
  for i in $(seq 150); do kill -0 $sp 2>/dev/null || break; curl -sf http://127.0.0.1:$port/health > /dev/null 2>&1 && break; sleep 1; done
  timeout 280 python3 -I /data/q27/w286/bench61.py --port $port --prompts /data/q27/w286/prompts --out $R/b-$t.jsonl --tag $t --server-log $R/b-$t.serve.log --model q --pf 2k,8k --dec1 0 --batches 8 --runs 3 --gen 128 --meta "{\"arm\":\"$1\",\"card\":$CARD}" > $R/b-$t.log 2>&1 && touch $R/b-$t.done
  kill $sp; for i in $(seq 20); do kill -0 $sp 2>/dev/null || break; sleep 1; done; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null; [ -f $R/b-$t.done ]; }
pass() { for a in $2; do bench1 $a $1 || echo "bench $a-$1 failed" >> $R/holds.txt; done; }
for a in A I S base main; do [ -f $R/kl-$a.json ] || cardrun read1 $a; done
for p in 1 2 3; do o="base I A"; q="FF FA base"; [ $p = 2 ] && { o="A I base"; q="base FA FF"; }; cardrun pass $p "$o"; cardrun pass ${p}f "$q"; done
echo ALLDONE >> $R/holds.txt
