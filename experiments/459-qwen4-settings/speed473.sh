#!/bin/bash
# speed473.sh K VAR TAG... -- labq step (one card, timing): serve rad/K<k>[-VAR].rad (tp 1, bf16 KV, no speculation), prefill 2k / 8k / 32k and decode c1 / c8 with bench473s.py -> speed/TAG.jsonl.
# A TAG ending in -ssuh0 serves with KTQI_MOE_SHARED_SUH=0 (the kernels' shared-scale path off).
set -e
W=/hero/q27/w473; K=$1 V=$2; shift 2; S=/hero/q27/w463/sdk2120; mkdir -p $W/speed
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=/hero/q27/w463/home-main
P=84$((CARD+5))4; PID=; trap '[ -n "$PID" ] && kill $PID 2>/dev/null && wait $PID 2>/dev/null' EXIT INT TERM
for T in "$@"; do
  o=$W/speed/$T; [ -e $o.ok ] && continue; rm -f $o.jsonl
  printf 'memory:\n  host-headroom-mib: 4096\nserver:\n  host: 127.0.0.1\n  port: %s\n  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"\nmodels:\n  q:\n    model: %s\n    tp: 1\n    kv-cache-dtype: bf16\n    max-model-len: 34816\n    max-num-seqs: 8\n    max-num-batched-tokens: 4096\n    ngram-placement: disk\n    embedding-placement: ram\n    num-speculative-tokens: 0\n' $P $W/rad/K$K${V:+-$V}.rad > $o.yaml
  case $T in *-ssuh0) export KTQI_MOE_SHARED_SUH=0;; *) unset KTQI_MOE_SHARED_SUH;; esac
  $S/bin/radiance --config $o.yaml > $o.log 2>&1 & PID=$!
  for i in $(seq 1 300); do sleep 2; kill -0 $PID 2>/dev/null || { tail -n 20 $o.log; exit 1; }; curl -sf 127.0.0.1:$P/health >/dev/null && break; done
  python3 -I $W/code/bench473s.py $P $T $o.jsonl warm:1,warm:8 1 && python3 -I $W/code/bench473s.py $P $T $o.jsonl pf:2000,pf:8000,pf:32000,dec:1,dec:8 3
  kill $PID; wait $PID 2>/dev/null || true; PID=; touch $o.ok
done
