#!/bin/bash
# post_attn.sh -- after the psp and off chunk drivers have finished: splice the 64 psp attention tensors into a copy of the shipped container, prove the pair (rxq.pairs mixes),
# compare the plain re-encode with the shipped planes, then the KL reads: psp-attn on jc228, base + psp-attn on the public golden (report-only, once). Restartable by its outputs.
cd /data/w299 && . ./env.sh
export RXQ_CENSUS=/data/w299/code/tools/store/census.py
B=rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad
while ! grep -q "CHUNKS DONE psp" logs/psp.log 2>/dev/null || ! grep -q "CHUNKS DONE off" logs/off.log 2>/dev/null; do sleep 30; done
[ -f rads/psp-attn.rad ] || python3 tools/splice_planes.py $B rads/psp-attn.rad jobs/psp > logs/splice-psp-attn.log 2>&1
python3 tools/splice_planes.py $B /data/w299/cmp_off.json jobs/off --compare > logs/compare-off.log 2>&1
K=$(ls jobs/psp | grep "^t-" | sed "s/^t-//; s/.safetensors$//" | paste -sd,)
python3 -m rxq.pairs mixes $B rads/psp-attn.rad --arm $K --planes record,suh,svh > logs/pairs-psp-attn.log 2>&1
rm -f rads/psp-kv.rad
tools/score_dad1.sh psp-attn /data/w299/rads/psp-attn.rad >> logs/score-psp-attn.out 2>&1
[ -d /data/w299/golden-public ] || while [ ! -d /data/w299/golden-public ]; do sleep 20; done
tools/score_dad1.sh base250-public /data/w299/rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad /data/w299/golden-public >> logs/score-public.out 2>&1
tools/score_dad1.sh psp-attn-public /data/w299/rads/psp-attn.rad /data/w299/golden-public >> logs/score-public.out 2>&1
echo "POST_ATTN DONE" >> logs/post_attn.log
