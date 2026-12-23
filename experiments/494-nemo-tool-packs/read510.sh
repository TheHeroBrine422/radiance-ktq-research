#!/bin/bash
# read510.sh RAD OUT.json -- (box2, inside a labq step with 2 cards) one KL read of a nemochonk container on the nemo-tools golden (131 documents, ~8 min).
# W510_BIN = another radiance binary; W510_PLACE=expert_tiered W510_POOL=34000 for containers that need experts in host memory (bf16 arms); W510_ENV=FILE replaces w465's env.
. ${W510_ENV:-/hero/q27/w465/tools/env.sh}; G=/hero/q27/w510/golden; M=$1 O=$2
export ROCR_VISIBLE_DEVICES=${LABQ_CARDS:?run me through labq}; [ -s $G/kld.json ] && [ -s "$M" ] || { echo "no golden or container"; exit 2; }
cat > $O.yaml <<Y
memory:
  host-headroom-mib: 8192
server:
  host: "127.0.0.1"
  port: $((8530 + ${LABQ_CARDS%%,*}))
  kernels: "libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub"
models:
  nemo:
    model: $M
    tp: 2
    p2p: on
    tp-wire: exact
    placement: ${W510_PLACE:-all_vram}
    host-pool-mib: ${W510_POOL:-0}
    kv-cache-dtype: bf16
    state-cache-dtype: f32
    embedding-placement: ram
    num-speculative-tokens: 0
    max-model-len: 32768
    max-num-seqs: 1
    max-num-batched-tokens: 4096
    kld-ref: $G
    kld-out: $O.part.json
Y
${W510_BIN:-$SDK/bin/radiance} --config $O.yaml > $O.log 2>&1 || { tail -n 25 $O.log; exit 4; }
mv $O.part.json $O && mv $O.part.json.rows $O.rows
