#!/bin/bash
# job510.sh record|floor2048|floor1024 -- (box2, one labq step, 2 cards) the bf16 golden of the nemo-tools documents from ref.rad (w465's settings, max-model-len
# 32768 for these documents), and floor reads: the same container against it at another prefill chunk size.  Finished parts are skipped.
. /hero/q27/w465/tools/env.sh; W=/hero/q27/w510; cd $W || exit 1; mkdir -p reads logs
export ROCR_VISIBLE_DEVICES=${LABQ_CARDS:?run me through labq}; PORT=$((8510 + ${LABQ_CARDS%%,*}))
run() { # NAME BATCH line... -- one offline radiance run
  local N=$1 B=$2; shift 2
  { cat <<Y
memory:
  host-headroom-mib: 8192
server:
  host: "127.0.0.1"
  port: $PORT
  kernels: "libr4d_nemochonk,libr4d,libgeneric,libavx,ktqi,spechub"
models:
  nemo:
    model: /hero/q27/w465/rad/ref.rad
    tp: 2
    p2p: on
    tp-wire: exact
    placement: all_vram
    host-pool-mib: 0
    kv-cache-dtype: bf16
    state-cache-dtype: f32
    embedding-placement: ram
    num-speculative-tokens: 0
    max-model-len: 32768
    max-num-seqs: 1
    max-num-batched-tokens: $B
Y
  for l in "$@"; do echo "    $l"; done; } > logs/$N.yaml
  $SDK/bin/radiance --config $W/logs/$N.yaml > logs/$N.log 2>&1; local rc=$?; grep -E " kld: |RC=" logs/$N.log | tail -n 12; return $rc; }
case $1 in
record)
  [ -e golden/gen.u8.model ] && exit 0
  rm -rf golden.part golden; run record 4096 "kld-record: $W/golden.part" "kld-corpus: $W/corpus/nemo-tools.jsonl" "kld-top: 512" || exit 4
  python3 -I - <<'P' || exit 5
import json, numpy as np
d = "/hero/q27/w510/golden.part"; z = json.load(open(d + "/kld.json")); meta = [json.loads(l) for l in open("/hero/q27/w510/corpus/meta.jsonl")]
want = np.fromfile("/hero/q27/w510/corpus/ids.i32", np.int32); got = np.fromfile(d + "/tokens.i32", np.int32)
assert len(z["docs"]) == len(meta) and all(x["tokens"] == m["tokens"] and x["score_from"] == m["prompt_tokens"] - 1 for x, m in zip(z["docs"], meta)), "documents differ"
assert np.array_equal(want, got), f"tokens differ: {len(want)} {len(got)}"
n = sum(m["scored"] for m in meta); assert z["rows"] == n, (z["rows"], n)
for f in ("gen.u8", "gen.u8.model"): np.ones(n, np.uint8).tofile(d + "/" + f)
print("golden ok:", len(meta), "documents,", len(got), "tokens identical to the generated ids,", n, "rows")
P
  mv golden.part golden ;;
floor*)
  b=${1#floor}; [ -e reads/$1.json.rows ] && exit 0
  run $1 $b "kld-ref: $W/golden" "kld-out: $W/reads/$1.part.json" || exit 4
  mv reads/$1.part.json reads/$1.json && mv reads/$1.part.json.rows reads/$1.json.rows ;;
*) exit 2 ;;
esac
