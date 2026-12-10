#!/bin/bash
# w328 serve328.sh PHASE -- dad1, card0 under flock: PHASE=plain | kld (a server without / with kld-serve; the same greedy requests, then, with the flag, 6 recorded documents)
# | record (--kld-record of the same 6 documents, no server). MODEL = the 2.00 bpw vram container. Out /data/w328/serve/<phase>/.
set -u
W=/data/w328; PHASE=$1; O=$W/serve/$PHASE; mkdir -p $O
MODEL=${MODEL:-/data/w253/rel/vram/qwen3.8-27b-exl3-v3-2.00bpw.rad}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 RADIANCE_HOME=$W/home270
RB=$W/sdk270p/bin/radiance; PORT=18328
Y=$O/run.yaml
{ echo "server:"; echo "  port: $PORT"; echo "memory:"; echo "  host-headroom-mib: 4096"; echo "models:"; echo "  w328:"
  echo "    model: $MODEL"; echo "    tp: 1"; echo "    kv-cache-dtype: bf16"; echo "    max-model-len: 16448"; echo "    max-num-seqs: 1"; echo "    num-speculative-tokens: 0"
  case $PHASE in
    record) rm -rf $O/gold; echo "    kld-record: $O/gold"; echo "    kld-top: 512"; echo "    kld-corpus: $W/corpus6.jsonl";;
    kld)    rm -rf $O/store; echo "    kld-serve: $O/store"; echo "    kld-serve-rows: 512";;
  esac; } > $Y
if [ $PHASE = record ]; then flock /root/card0.lock $RB --config $Y > $O/server.log 2>&1; echo rc=$?; exit; fi
flock /root/card0.lock bash -c "
  $RB --config $Y > $O/server.log 2>&1 &
  SP=\$!
  for i in \$(seq 1 120); do curl -s localhost:$PORT/v1/models > $O/models.json 2>/dev/null && [ -s $O/models.json ] && break; sleep 2; done
  python3 $W/tools/client328.py $PORT $PHASE $O $W/corpus6.jsonl > $O/client.log 2>&1; echo client rc=\$? >> $O/client.log
  kill \$SP; wait \$SP
"
