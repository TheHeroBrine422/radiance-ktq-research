#!/bin/bash
# job485.sh STAGE (box2, a step of labq group w485-27b; cards come from labq) -- replaces run485.sh, whose benches failed: w286's prompt directory is gone.  Finished sub-steps are skipped.
#   build    (no card) qwen35_ktq from keptn main ef305bb (src-base) + b0's ktqi.so -> home0, the right "unchanged" control (run485's `main` was w463's older keptn main)
#   start    every bench config served once with one short request a kind, home0 included
#   digest   bench_twopass outputs of mad, b1 (this branch) against b0 (ef305bb): the y digests must be equal
#   read0    --kld-ref jc228 of the shipped 2.50 on home0 -> res/kl-base0.*, compared bitwise with res/kl-base
#   pass P   one bench pass: base0 base I A FF FA, order turned round on even P
set -u
W=/hero/q27/w485; R=$W/res2; mkdir -p $R; G=/data/q27/queue/slices/golden-jc228; SDK=/hero/q27/w463/sdk2120; B=/data/q27/queue/rel/host-emb/qwen3.8-27b-exl3-v3-2.50bpw.rad; PR=/hero/q27/w318/prompts
export PATH=/opt/rocm-10.1/bin:/usr/local/bin:/usr/bin:/bin LD_LIBRARY_PATH=/opt/rocm-10.1/lib:/data/q27/ffmpeg-libs; ulimit -n 65536; cd $W; sp=""
trap '[ -n "$sp" ] && kill $sp 2>/dev/null' EXIT INT TERM
rad() { case $1 in base|base0) echo $B;; *) echo $W/mix/$1.rad;; esac; }; home() { [ $1 = base0 ] && echo $W/home0 || echo $W/home; }
stop() { kill $sp 2>/dev/null; for i in $(seq 30); do kill -0 $sp 2>/dev/null || break; sleep 1; done; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null; sp=""; }
bench() { # bench ARM TAG PF DEC BATCH RUNS GEN
  local o=$R/b-$2 port=$((8530 + CARD)) ok=0; [ -f $o.done ] && return 0; rm -f $o.jsonl
  printf 'memory:\n  host-headroom-mib: 8192\nserver:\n  host: 127.0.0.1\n  port: %s\nmodels:\n  q:\n    model: %s\n    tp: 1\n    kv-cache-dtype: bf16\n    max-model-len: 24576\n    max-num-seqs: 8\n    max-num-batched-tokens: 2048\n    embedding-placement: ram\n    num-speculative-tokens: 0\n' $port $(readlink -f $(rad $1)) > $o.yaml
  RADIANCE_HOME=$(home $1) $SDK/bin/radiance --config $o.yaml > $o.serve.log 2>&1 & sp=$!
  for i in $(seq 150); do kill -0 $sp 2>/dev/null || break; curl -sf http://127.0.0.1:$port/health > /dev/null 2>&1 && { ok=1; break; }; sleep 1; done
  [ $ok = 1 ] && timeout 280 python3 -I /data/q27/w286/bench61.py --port $port --prompts $PR --out $o.jsonl --tag $2 --server-log $o.serve.log --model q --pf $3 --dec1 $4 --batches $5 --runs $6 --gen $7 --meta "{\"arm\":\"$1\",\"card\":$CARD}" > $o.log 2>&1 && touch $o.done
  stop; [ -f $o.done ] || { echo "BENCH FAILED $1 $2"; tail -n 5 $o.log $o.serve.log; return 1; }; echo "ok $2"; }
case $1 in
build) export ROCR_VISIBLE_DEVICES= ; source /data/q27/tools/build-env.sh
  OFF=$(grep -oE "^option\(KTQ_BUILD_[A-Z0-9_]+" src-base/CMakeLists.txt | sed "s/option(//" | grep -vE "TESTS|QWEN35$" | sed "s/^/-D/;s/$/=OFF/")
  [ -f bq0/build.ninja ] || nice cmake -S src-base -B bq0 -G Ninja -DCMAKE_PREFIX_PATH=$SDK -DCMAKE_BUILD_TYPE=Release $OFF -DKTQ_BUILD_TESTS=OFF || exit 1
  nice ninja -C bq0 -j4 || exit 1; rm -rf home0 home0.p; cp -rs /hero/q27/w463/home-main $W/home0.p; rm home0.p/kernels/ktqi.so home0.p/architectures/qwen35_ktq.so
  cp b0/radiance_home/kernels/ktqi.so home0.p/kernels/ && cp bq0/radiance_home/architectures/qwen35_ktq.so home0.p/architectures/ && mv home0.p home0;;
start) rc=0; for a in base0 base I A FF FA; do bench $a start-$a 4k:1:0 0:1:0 8:1:0 1 16 || rc=1; done; [ $rc = 0 ] && touch $R/start.ok; exit $rc;;
digest) cd t; for b in b0 b1; do for k in 2 2.5 3 4 6 8; do ./$b/bench_twopass ./$b/ktqi.so --rate $k --shapes gate_up,down,attn_qg,attn_k,attn_o,gdn_qkv,gdn_z --m 1,2,3,4,8,16,32,48,64,100,128,512,2048 --modes f16,a8,a8q --reps 1 || exit 1; done | awk '$(NF-1)=="y"{print $1,$2,$3,$4,$5,$NF} /rate K/{match($0,/rate K[0-9.]+/); print substr($0,RSTART,RLENGTH)}' > $R/digest-$b.txt; done
  n=$(grep -vc rate $R/digest-b0.txt); [ $n -gt 500 ] || { echo "only $n digests"; exit 1; }; cmp $R/digest-b0.txt $R/digest-b1.txt && echo "IDENTICAL $n digests" > $R/digest.txt || { echo "DIFFERENT $(diff $R/digest-b0.txt $R/digest-b1.txt | grep -c '^<') of $n" > $R/digest.txt; }; cat $R/digest.txt;;
read0) o=$W/res/kl-base0; if [ ! -f $o.json ]; then sed "s#kl-base.json.part#kl-base0.json.part#" $W/res/kl-base.yaml > $o.yaml; grep -q kl-base0 $o.yaml || exit 1
  RADIANCE_HOME=$W/home0 $SDK/bin/radiance --config $o.yaml > $o.log 2>&1 && mv $o.json.part.rows $o.json.rows && mv $o.json.part $o.json || exit 1; fi
  python3 -I ana375.py $G res/kl-base0.json.rows res/kl-base.json.rows $R/base0-base.json;;
pass) A="base0 base I A FF FA"; [ $(($2 % 2)) = 0 ] && A=$(echo $A | tr ' ' '\n' | tac | tr '\n' ' '); for a in $A; do bench $a p$2-$a 4k,8k 0 8 3 128 || exit 1; done; touch $R/pass$2.ok;;
esac
