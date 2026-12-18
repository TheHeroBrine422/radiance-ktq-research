#!/bin/bash
# final_reads2.sh -- after the first psp in_proj_qkv chunk (12 layers): the attention + ssm_z + ssm_out + 12 ssm_qkv arm on jc228 and the public golden, then PAUSE removed
cd /data/w299
while [ "$(ls jobs/psp-ssm | grep -c 't-.*in_proj_qkv')" -lt 12 ]; do sleep 20; done
sleep 5
mkdir -p jobs/psp-ssm-zoq; for f in jobs/psp-ssm/t-*in_proj_z*.safetensors jobs/psp-ssm/t-*out_proj*.safetensors jobs/psp-ssm/c9-*out_proj*.safetensors jobs/psp-ssm/t-*in_proj_qkv*.safetensors; do ln -sf /data/w299/$f jobs/psp-ssm-zoq/$(basename $f); done
touch /data/w299/PAUSE
tools/splice_score.sh psp-attn-zoq jobs/psp,jobs/psp-ssm-zoq > logs/score-psp-attn-zoq.out 2>&1
tools/splice_score.sh psp-attn-zoq-public16k jobs/psp,jobs/psp-ssm-zoq /data/w299/golden-public16k >> logs/score-psp-attn-zoq.out 2>&1
rm -f /data/w299/PAUSE; echo "FINAL READS2 DONE" >> logs/score-psp-attn-zoq.out
