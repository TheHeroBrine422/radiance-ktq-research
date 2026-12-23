#!/bin/bash
# kl.sh NAME ROLES [record] -- (box2, two cards from labq) switch a copy of arms.rad to ROLES and score it against w465's native reference (NAME.n) and the
# all-bf16-trunk reference (NAME.t). env: MODEL (another container, read as it is), PLUGHOME (RADIANCE_HOME), BATCH (prefill chunk), TEST=1 (start test:
# one document, outputs under start/, no failure exit).
set -eu
W=/hero/q27/w509; K=$W/kl; A=$1 ROLES=$2; D=$K; [ -z "${TEST:-}" ] || D=$W/start; mkdir -p $D
if [ -z "${TEST:-}" ]; then
  [ -e $K/$A.done ] && exit 0
  if [ -e $W/start/$A.fail ]; then cp $W/start/$A.fail $K/$A.fail; touch $K/$A.done; echo "not servable today: $(cat $K/$A.fail)"; exit 0; fi
fi
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=${PLUGHOME:-/hero/q27/w463/home-main}
if [ -z "${MODEL:-}" ]; then . $W/code/pick.sh; python3 -I $W/code/radpatch.py arm $MODEL $ROLES; fi
rm -f $D/$A.n.json* $D/$A.t.json* $D/$A.fail
L3=""
if [ -n "${TEST:-}" ]; then L1="kld-ref: $K/ref1"; L2="kld-out: $D/$A.n.json"
elif [ "${3:-}" = record ]; then rm -rf $K/ref-allbf; export RADIANCE_KLD_REF2=$K/ref240 RADIANCE_KLD_OUT2=$D/$A.n.json; L1="kld-record: $K/ref-allbf"; L2="kld-corpus: $K/kl240.jsonl"; L3="kld-top: 512"
else export RADIANCE_KLD_REF2=$K/ref-allbf RADIANCE_KLD_OUT2=$D/$A.t.json; L1="kld-ref: $K/ref240"; L2="kld-out: $D/$A.n.json"; fi
cat > $D/$A.yaml <<Y
memory:
  host-headroom-mib: 8192
server:
  host: "127.0.0.1"
  port: $((8500 + ${CARD%%,*}))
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
rc=0; /hero/q27/w465/sdk2/bin/radiance --config $D/$A.yaml > $D/$A.log 2>&1 || rc=$?
if [ $rc = 0 ] && [ -s $D/$A.n.json.rows ]; then [ -n "${TEST:-}" ] && echo ok > $D/$A.ok; [ -n "${TEST:-}" ] || touch $K/$A.done; exit 0; fi
tail -30 $D/$A.log
if [ -n "${TEST:-}" ]; then { grep -m3 -E "^radiance:|^E|out of memory" $D/$A.log || echo "rc=$rc, no error line"; } > $D/$A.fail; exit 0; fi
exit 1
