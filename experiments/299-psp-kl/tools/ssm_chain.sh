#!/bin/bash
# ssm_chain.sh -- after post_attn.sh: the plain re-encode (reproduction proof + proxy pairs) and the psp encode of the linear-attention families, z then out then qkv
cd /data/w299
while ! grep -q "POST_ATTN DONE" logs/post_attn.log 2>/dev/null; do sleep 30; done
(setsid nohup tools/chunks_ssm.sh off jobs/off-ssm in_proj_z out_proj in_proj_qkv > /dev/null 2>&1 < /dev/null &)
tools/chunks_ssm.sh psp jobs/psp-ssm in_proj_z out_proj in_proj_qkv
