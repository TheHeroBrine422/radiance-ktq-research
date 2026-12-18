#!/bin/bash
cd /data/w299
touch /data/w299/PAUSE
G=/data/w299/golden-public16k
rm -f scores/base250-public.* scores/psp-attn-public.*
tools/score_dad1.sh base250-public16k /data/w299/rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad $G >> logs/score-public16k.out 2>&1
tools/score_dad1.sh psp-attn-public16k /data/w299/rads/psp-attn.rad $G >> logs/score-public16k.out 2>&1
rm -f /data/w299/PAUSE
echo "PUB16K DONE" >> logs/score-public16k.out
