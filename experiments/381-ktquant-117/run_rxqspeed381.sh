#!/bin/bash
# run_rxqspeed381.sh OUTDIR -- (dad1, idle card) our production encoder (rxq quant: v3.toml settings, H_out, #117, C9 on writers, stage profiler on) on the same 3 tensors and K 4, 2.5, 3.375,
# mirrored with exl3v3_tool tensor (run_encspeed381.sh variant A) is NOT interleaved here: the caller runs this once before and once after run_encspeed381.sh (A / B / B / A over the two scripts).
# log.jsonl has the per-stage seconds. Holds the card lock throughout.
O=${1:-/data/w381/rxqspeed}; mkdir -p $O; P=/data/w381/pack; L=model.language_model.layers
source /data/w299/env.sh
export PYTHONPATH=/data/w381/code/tools/pipeline:$PYTHONPATH RXQ_RXM=/data/w299/code
exec flock /root/card0.lock bash -c "
echo START \$(date +%T); uptime
for spec in 'L10gate $L.10.mlp.gate_proj' 'L10qkv $L.10.linear_attn.in_proj_qkv' 'L39o $L.39.self_attn.o_proj'; do
  set -- \$spec; tag=\$1; key=\$2
  python3 -m rxq quant --keys \$key -K ${KLIST:-4,2.5,3.375} --ckpt $P/ckpt --hess $P/hess --hout $P/hout -o $O/\$tag.K{K} --device 0 --seed-offset 7 > $O/\$tag.log 2>&1 || echo FAIL \$tag
  echo done \$tag \$(date +%T)
done; uptime; echo END"
