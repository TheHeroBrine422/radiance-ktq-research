#!/bin/bash
# final_reads.sh -- after the last psp out_proj chunk: the attention + ssm_z + ssm_out arm (160 tensors): jc228 and the public golden (<= 16k-token documents), then removes PAUSE
cd /data/w299
touch /data/w299/PAUSE
while [ "$(ls jobs/psp-ssm | grep -c 't-.*\(in_proj_z\|out_proj\)')" -lt 96 ]; do sleep 20; done
sleep 5
mkdir -p jobs/psp-ssm-zo; for f in jobs/psp-ssm/t-*in_proj_z*.safetensors jobs/psp-ssm/t-*out_proj*.safetensors jobs/psp-ssm/c9-*out_proj*.safetensors; do ln -sf /data/w299/$f jobs/psp-ssm-zo/$(basename $f); done
tools/splice_score.sh psp-attn-zo jobs/psp,jobs/psp-ssm-zo > logs/score-psp-attn-zo.out 2>&1
tools/splice_score.sh psp-attn-zo-public16k jobs/psp,jobs/psp-ssm-zo /data/w299/golden-public16k > logs/score-psp-attn-zo-public.out 2>&1
tools/splice_score.sh psp-attn-z-public16k jobs/psp,jobs/psp-ssm-z /data/w299/golden-public16k >> logs/score-psp-attn-zo-public.out 2>&1
rm -f /data/w299/PAUSE; echo "FINAL READS DONE" >> logs/score-psp-attn-zo.out
