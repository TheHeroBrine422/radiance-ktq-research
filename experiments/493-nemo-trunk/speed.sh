#!/bin/bash
# speed.sh TAG ROLES SPEC(on|off) -- (box2, two cards from labq) switch arms.rad to ROLES, start the served TP2 nemochonk config (w474's A/B: radiance-ktq r0.7.5
# example, 210 W; max-model-len 262144 here so the all-bf16 arm fits), time c1 / c8 decode and 8k prefill, stop the server. Output speed/TAG.jsonl.
set -u
unset MODEL
W=/hero/q27/w509; R=$W/speed; TAG=$1 ROLES=$2 SPEC=$3; PORT=$((8600 + ${CARD%%,*})); mkdir -p $R; [ -e $R/$TAG.done ] && exit 0
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=/hero/q27/w474/home-rel075 KTQI_MOE_H_A8=1
. $W/code/pick.sh; python3 -I $W/code/radpatch.py arm $MODEL $ROLES || exit 1
sed -e "s#^    model: .*#    model: $MODEL#; s#^  port: .*#  port: $PORT#; s#^  nemochonk-nano-95b-h385-fast:#  nemo:#; s#max-model-len: 1048576#max-model-len: 262144#" /hero/q27/w474/rel/fast-r075.yaml > $R/$TAG.yaml
[ $SPEC = off ] && sed -i '/^    draft-/d; s/num-speculative-tokens: 3/num-speculative-tokens: 0/' $R/$TAG.yaml
/hero/q27/w463/sdk2120/bin/radiance --config $R/$TAG.yaml > $R/$TAG.serve.log 2>&1 & P=$!
trap 'kill -TERM $P 2>/dev/null; for i in $(seq 60); do kill -0 $P 2>/dev/null || break; sleep 1; done; kill -KILL $P 2>/dev/null' EXIT INT TERM
for i in $(seq 450); do sleep 2; curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; kill -0 $P 2>/dev/null || { tail -30 $R/$TAG.serve.log; exit 1; }; done
rocm-smi --showmaxpower | grep Max
python3 -I $W/code/bench474s.py $PORT $TAG $R/$TAG.warm.jsonl warm:1,warm:8 1 || exit 1
rm -f $R/$TAG.jsonl
python3 -I $W/code/bench474s.py $PORT $TAG $R/$TAG.jsonl dec:1,dec:8,pf:8192 5 || { tail -30 $R/$TAG.serve.log; exit 1; }
touch $R/$TAG.done
