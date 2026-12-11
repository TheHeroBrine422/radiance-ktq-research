#!/bin/bash
# drive1.sh (dad1) -- w346 item 1: native radiance reads of the SHIPPED KTQ-V1 2.50 container with the recurrent state cache f32 vs f16 (state-cache-dtype) at prefill chunk 2048 (the
# default: the state is stored / rounded once per 2048 tokens) and 64 (radiance's minimum chunk quantum: every 64 tokens), on LC-A, F2-CX A-style cxA (= pools314 cx A, F-CX A) and xcA.
# Restartable (score346.sh skips a finished NAME).
S=/data/w346/code/score346.sh; RAD=/data/w332/models/v1-2.50.rad; SUB=/data/w346/sub
for pool in lcA cxA xcA; do
  case $pool in lcA) ML=16448;; *) ML=16448;; esac
  for cfg in "f32 2048" "f16 2048" "f32 64" "f16 64"; do
    set -- $cfg
    [ "$pool" = xcA ] && [ "$2" = 64 ] && continue
    $S v1250-$pool-$1-c$2 $RAD $SUB/$pool/golden $1 $2 $ML >> /data/w346/logs/drive1.log 2>&1
  done
done
echo ALL DONE >> /data/w346/logs/drive1.log
