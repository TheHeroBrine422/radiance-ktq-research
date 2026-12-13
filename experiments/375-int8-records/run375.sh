#!/bin/bash
# run375.sh STAGE [ARGS] (box2, through w323's queue) -- #365 (w375): per-tensor stock int8 (i8a8h) records in qwen35_ktq (keptn's
# radiance-ktq, branch wip/w375-int8-records): the shipped KTQ-V1 7.00 with its K7.5 tensors' groups (sets375.txt s7ab) as int8 records.
#   build            (@cpu) the wip branch's ktqi.so + qwen35_ktq.so (src-oot.tar) against w371's radiance v2.9.0 SDK
#                    (/hero/q27/w371/sdk290mm, built by W371-BUILD) -> W/home (the SDK's stock plugins + these two). Build tree in $RAMBUILD.
#   mk               (@cpu) int8rec375.py pack + splice (GPTQ stock-form codes, enc-gptq) of the shipped 7.00 -> W/rel/{i8,sp}-s7-7.00.rad, check
#   read TAG RAD     (one card, $CARD) --kld-ref of jc228 (scored rows by its gen mask), bf16 KV, 1 seq, embedding ram -> W/res/TAG.json(.rows)
#   read2 TAG RAD    (@cpu: takes a free card pair itself, never holds one while waiting for the other) the same read at TP2
#   benchset         (one card, $CARD, held for the whole set) w286's bench61.py end-to-end rows, shipped 7.00 (base) vs i8-s7-7.00 (i8),
#                    DFlash2 off / on, interleaved passes A (base, i8) and B (i8, base): prefill 2k / 8k / 32k, decode batch 1 (ctx 0 / 8k),
#                    concurrent 2 / 4 / 8 / 16 streams -> W/res/bench-{base,i8}-{off,on}-{A,B}[-tp2].jsonl
#   benchset2        (@cpu: a free card pair, held for the whole set) the same at TP2
#   ana              (@cpu) ana375.py over the read pairs present -> W/res/ana-*.json; verdict lines in W/events.log
set -u
W=/hero/q27/w375; Q=/data/q27; G=/data/q27/queue/slices/golden-jc228; L=$Q/locks; PY=$Q/venv/bin/python; X=$(dirname $(readlink -f $0))
SDK=/hero/q27/w371/sdk290mm
mkdir -p $W/logs $W/res $W/rel; ulimit -n 65536
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:$Q/ffmpeg-libs
say() { echo "$(date +%T) $*" >> $W/logs/run375.log; echo "$*"; }
ev() { echo "$(TZ=America/Chicago date '+%F %T %Z') W375 $1: $2" >> $W/events.log; say "$1: $2"; [ "${2%% *}" = PASS ]; }
BASE=/hero/q27/xgap/refs/host-emb/qwen3.8-27b-exl3-v3-7.00bpw.rad

st_build() {
  . $Q/tools/build-env.sh
  local O=$W/src-oot K=$RAMBUILD/w375/oot rc=0
  [ -x $SDK/bin/radiance ] || { ev build "FAIL no SDK at $SDK (W371-BUILD)"; return 1; }
  rm -rf $O $K && mkdir -p $O $K && tar -x -C $O --strip-components=1 -f $W/src-oot.tar || return 1
  cmake -S $O -B $K -G Ninja -DCMAKE_PREFIX_PATH=$SDK -DCMAKE_BUILD_TYPE=Release -DKTQ_BUILD_TESTS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_GEMMA4=OFF \
    -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_BAILING_KERNELS=OFF -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_NEMOTRON35_EMBED=OFF -DKTQ_BUILD_HY4=OFF \
    -DKTQ_BUILD_RICURSIVE=OFF -DKTQ_BUILD_QWEN4=OFF -DKTQ_BUILD_QWEN4_PREFILL_KERNELS=OFF -DKTQ_BUILD_DEEPSEEK41=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx1201 > $W/logs/conf-oot.log 2>&1 && nice -n 5 cmake --build $K -j${J:-12} > $W/logs/build-oot.log 2>&1; rc=$?
  [ $rc = 0 ] || { ev build "FAIL oot rc $rc (logs/build-oot.log)"; return 1; }
  rm -rf $W/home && mkdir -p $W/home/kernels $W/home/architectures
  for f in $SDK/share/radiance/kernels/*.so; do ln -s $f $W/home/kernels/; done
  for f in $SDK/share/radiance/architectures/*.so; do ln -s $f $W/home/architectures/; done
  cp $K/radiance_home/kernels/ktqi.so $W/home/kernels/ && cp $K/radiance_home/architectures/qwen35_ktq.so $W/home/architectures/ && rm -rf $K
  ev build "PASS sdk $($SDK/bin/radiance --version 2>&1 | head -1); oot $(cat $W/src-oot.head)"
}

st_mk() {
  local N=$(awk '$1=="s7ab"{$1="";print}' $X/sets375.txt)
  [ -f $W/rel/i8-s7-7.00.rad ] || nice $PY -I $X/int8rec375.py pack $BASE $W/rel/i8-s7-7.00.rad $W/enc-gptq $N >> $W/logs/mk.log 2>&1 || { ev mk "FAIL pack"; return 1; }
  [ -f $W/rel/sp-s7-7.00.rad ] || nice $PY -I $X/int8rec375.py splice $BASE $W/rel/sp-s7-7.00.rad $W/enc-gptq $N >> $W/logs/mk.log 2>&1 || { ev mk "FAIL splice"; return 1; }
  nice $PY -I $X/int8rec375.py check $BASE $W/rel/i8-s7-7.00.rad $W/rel/sp-s7-7.00.rad $N > $W/rel/check-s7-7.00.json 2>> $W/logs/mk.log
  local rc=$?
  ev mk "$([ $rc = 0 ] && echo PASS || echo FAIL) $(cut -c1-300 $W/rel/check-s7-7.00.json)"
}

rad() {   # rad CARDS TP OUT RAD [flags]: the --kld-ref read (YAML from the refused command line, then --config)
  local cards=$1 tp=$2 o=$3 m=$4; shift 4
  local B=$SDK/bin/radiance
  [ -f $o.json ] && return 0
  rm -f $o.json.part $o.json.part.rows
  $B --tp $tp --kv-cache-dtype bf16 --max-model-len 16448 --host-headroom-mib 8192 --model $m --max-num-seqs 1 --embedding-placement ram \
     --kld-ref $G --kld-out $o.json.part "$@" 2>&1 | tail -n +2 > $o.yaml
  grep -q '^models:' $o.yaml || { say "no YAML for $o"; return 2; }
  RADIANCE_HOME=$W/home ROCR_VISIBLE_DEVICES=$cards HIP_VISIBLE_DEVICES=$(seq -s, 0 $((tp - 1))) timeout 7200 $B --config $o.yaml > $o.log 2>&1 \
    && [ -f $o.json.part ] && mv $o.json.part.rows $o.json.rows && mv $o.json.part $o.json
}

pair() {   # sets $got to a free card pair (non-blocking tries; never holds one card while waiting for the other), fds fa / fb held
  got=""
  while [ -z "$got" ]; do
    for p in ${PAIRS:-0,2 1,3 0,1 2,3 0,3 1,2}; do
      local a=${p%,*} b=${p#*,}
      exec {fa}>$L/card$a.lock; if flock -n $fa; then
        exec {fb}>$L/card$b.lock; if flock -n $fb; then got=$p; break; fi
        exec {fb}>&-
      fi
      exec {fa}>&-
    done
    [ -n "$got" ] || sleep 60
  done
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 40 ]; do sleep 30; done
}

st_read() {
  local t=$1 m=$2; : ${CARD:?}
  rad $CARD 1 $W/res/$t $m; local rc=$?
  ev "read $t" "$([ $rc = 0 ] && [ -f $W/res/$t.json.rows ] && echo PASS || echo FAIL rc $rc)"
}

st_read2() {
  local t=$1 m=$2 rc=0
  if [ ! -f $W/res/$t.json ]; then pair; say "read2 $t: cards $got"; rad $got 2 $W/res/$t $m; rc=$?; exec {fa}>&- {fb}>&-; fi
  ev "read2 $t" "$([ $rc = 0 ] && [ -f $W/res/$t.json.rows ] && echo PASS || echo FAIL rc $rc)"
}

bench() {   # bench CARDS TP TAG RAD DF: one server, bench61.py, stop the server (by PID)
  local cards=$1 tp=$2 t=$3 m=$4 df=$5 R=$W/res
  [ -f $R/bench-$t.done ] && return 0
  local port=$((8375 + ${cards%%,*})) spec=""
  [ "$df" = off ] && spec="    num-speculative-tokens: 0"
  cat > $R/bench-$t.yaml <<YEOF
memory:
  host-headroom-mib: 8192
server:
  host: 127.0.0.1
  port: $port
models:
  q:
    model: $(readlink -f $m)
    tp: $tp
    kv-cache-dtype: bf16
    max-model-len: 40960
    max-num-seqs: 16
    max-num-batched-tokens: 2048
    embedding-placement: ram
$spec
YEOF
  RADIANCE_HOME=$W/home ROCR_VISIBLE_DEVICES=$cards $SDK/bin/radiance --config $R/bench-$t.yaml > $R/bench-$t.serve.log 2>&1 &
  local sp=$! ok=0 i
  for i in $(seq 1 240); do kill -0 $sp 2>/dev/null || break; curl -sf http://127.0.0.1:$port/health > /dev/null 2>&1 && { ok=1; break; }; sleep 2; done
  if [ $ok = 1 ]; then
    rocm-smi --showmeminfo vram | grep Used > $R/bench-$t.vram.txt
    python3 -I $Q/w286/bench61.py --port $port --prompts $Q/w286/prompts --out $R/bench-$t.jsonl --tag $t --server-log $R/bench-$t.serve.log \
      --model q --pf 2k,8k,32k --dec1 0,8k --batches 2,4,8,16 --runs 3 --gen 256 \
      --meta "{\"rad\":\"$(basename $m)\",\"df\":\"$df\",\"tp\":$tp,\"cards\":\"$cards\"}" > $R/bench-$t.log 2>&1 && touch $R/bench-$t.done
  fi
  kill $sp 2>/dev/null; for i in $(seq 1 30); do kill -0 $sp 2>/dev/null || break; sleep 1; done; kill -9 $sp 2>/dev/null; wait $sp 2>/dev/null
  [ -f $R/bench-$t.done ]
}

benchset() {   # benchset CARDS TP SUFFIX
  local cards=$1 tp=$2 sf=$3 n=0 bad=0 pass arm df m
  for pass in A B; do
    for df in off on; do
      for arm in $([ $pass = A ] && echo base i8 || echo i8 base); do
        m=$([ $arm = base ] && echo $BASE || echo $W/rel/i8-s7-7.00.rad)
        bench $cards $tp $arm-$df-$pass$sf $m $df || bad=$((bad + 1)); n=$((n + 1))
      done
    done
  done
  ev "benchset$sf" "$([ $bad = 0 ] && echo PASS || echo FAIL) $((n - bad)) / $n rows (cards $cards)"
}
st_benchset() { : ${CARD:?}; benchset $CARD 1 ""; }
st_benchset2() { pair; say "benchset2: cards $got"; benchset $got 2 -tp2; local rc=$?; exec {fa}>&- {fb}>&-; return $rc; }

st_ana() {
  local ok=1 a b n
  for p in "base-7.00 i8-s7-7.00" "sp-s7-7.00 i8-s7-7.00" "i8-s7-7.00 i8-s7-7.00-tp2"; do
    set -- $p; a=$1 b=$2; n=$a--$b
    [ -f $W/res/$a.json.rows ] && [ -f $W/res/$b.json.rows ] || { say "ana $n: reads missing"; ok=0; continue; }
    $PY -I $X/ana375.py $G $W/res/$a.json.rows $W/res/$b.json.rows $W/res/ana-$n.json > $W/res/ana-$n.txt 2>&1 || ok=0
    ev "ana $n" "$($PY -c "import json; r=json.load(open('$W/res/ana-$n.json')); print('DONE', r['tier'], 'KL', round(r['kl_scored_a'], 6), round(r['kl_scored_b'], 6), 'ratio', round(r['ratio_of_doc_sums'], 5), [round(x, 5) for x in r['ratio_ci90']], 'max row diff', r['max_abs_row_kl_diff'])")"
  done
  [ $ok = 1 ]
}

case "$1" in
  build) st_build ;; mk) st_mk ;; read) st_read $2 $3 ;; read2) st_read2 $2 $3 ;; benchset) st_benchset ;; benchset2) st_benchset2 ;;
  ana) st_ana ;;
  *) echo "usage: run375.sh build | mk | read TAG RAD | read2 TAG RAD | benchset | benchset2 | ana"; exit 2 ;;
esac
