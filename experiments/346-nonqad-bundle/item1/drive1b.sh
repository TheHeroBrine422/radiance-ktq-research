#!/bin/bash
# drive1b.sh (dad1) -- w346 item 1: the same native f32 vs f16 state reads (chunk 2048) on the KTQ-V1.1 2.50 and 3.00 files (is the f16 state also free on healed / higher-K files?)
S=/data/w346/code/score346.sh; SUB=/data/w346/sub
for f in "v11-250 /data/w332/models/qwen3.8-27b-exl3-v3.1-2.50bpw.rad" "v11-300 /data/w346/models/qwen3.8-27b-exl3-v3.1-3.00bpw.rad"; do
  set -- $f; tag=$1; rad=$2
  for pool in lcA cxA xcA; do for st in f32 f16; do $S $tag-$pool-$st-c2048 $rad $SUB/$pool/golden $st 2048 16448 >> /data/w346/logs/drive1b.log 2>&1; done; done
done
echo ALL DONE >> /data/w346/logs/drive1b.log
