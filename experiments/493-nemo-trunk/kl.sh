#!/bin/bash
# kl.sh ARM ROLES [record] -- (box2, two cards from labq) switch arms.rad to ROLES, score it against w465's native reference and against the all-bf16-trunk
# reference (record: write that reference instead). Outputs kl/ARM.n.json{,.rows} (native) and kl/ARM.t.json{,.rows} (bf16 trunk; not for record).
set -eu
W=/hero/q27/w509; K=$W/kl; A=$1 ROLES=$2
[ -e $K/$A.done ] && exit 0
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=/hero/q27/w463/home-main
# env: MODEL (default arms.rad, switched to ROLES; another file is read as it is), PLUGHOME (RADIANCE_HOME), BATCH (prefill chunk)
MODEL=${MODEL:-$W/arms.rad}; export RADIANCE_HOME=${PLUGHOME:-$RADIANCE_HOME}
[ $MODEL != $W/arms.rad ] || python3 -I $W/code/radpatch.py arm $W/arms.rad $ROLES
rm -f $K/$A.n.json* $K/$A.t.json* $K/$A.fail
if [ "${3:-}" = record ]; then
  rm -rf $K/ref-allbf; export RADIANCE_KLD_REF2=$K/ref240 RADIANCE_KLD_OUT2=$K/$A.n.json
  L1="kld-record: $K/ref-allbf"; L2="kld-corpus: $K/kl240.jsonl"; L3="kld-top: 512"
else
  export RADIANCE_KLD_REF2=$K/ref-allbf RADIANCE_KLD_OUT2=$K/$A.t.json
  L1="kld-ref: $K/ref240"; L2="kld-out: $K/$A.n.json"; L3=""
fi
cat > $K/$A.yaml <<Y
memory:
  host-headroom-mib: 8192
server:
  host: "127.0.0.1"
  port: 8493
  kernels: "libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub"
models:
  nemo:
    model: $MODEL
    tp: 2
    p2p: on
    tp-wire: exact
    placement: all_vram
    host-pool-mib: 0
    kv-cache-dtype: bf16
    state-cache-dtype: f32
    embedding-placement: ram
    num-speculative-tokens: 0
    max-model-len: 16384
    max-num-seqs: 1
    max-num-batched-tokens: ${BATCH:-4096}
    $L1
    $L2
    $L3
Y
/hero/q27/w465/sdk2/bin/radiance --config $K/$A.yaml >  $K/$A.log 2>&1 || { tail -30 $K/$A.log
  # a plugin refusal is this arm's result, not a reason to drop the arms queued behind it
  if grep -q "dtype this kernel does not serve" $K/$A.log; then touch $K/$A.fail $K/$A.done; exit 0; fi; exit 1; }
[ -s $K/$A.n.json.rows ] || { tail -30 $K/$A.log; echo "no rows"; exit 1; }
[ "${3:-}" = record ] || [ -s $K/$A.t.json.rows ] || { echo "no bf16-trunk rows"; exit 1; }
touch $K/$A.done
