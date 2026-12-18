#!/bin/bash
# stream_ssm.sh -- colo -> VM pipe -> dad1: the 48 linear-attention layers' in_proj_qkv / in_proj_z / out_proj weights (extract_keys.py), their calib input Hessians and H_out (bn)
# into /data/w299/in2/{ckpt,hess,hout}
COLO=/workspace/rad-local/bin/ssh-r640.sh
DAD=/workspace/rad-local/bin/ssh-dad1.sh
$DAD 'mkdir -p /data/w299/in2/ckpt /data/w299/in2/hess /data/w299/in2/hout'
cat /workspace/forks/rad-exl3-mix-w299/experiments/299-psp-kl/stage/extract_keys.py | $COLO 'cat > /data/work/w299/extract_keys.py; cd /data/work/w299 && python3 extract_keys.py /data/models/qwen38-27b-bf16 /data/work/w299/ckpt-ssm "\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"'
$COLO 'cd /data/work/w299/ckpt-ssm && tar cf - model.safetensors' | $DAD 'tar xf - -C /data/w299/in2/ckpt' && echo ckpt done
$COLO 'cd /data/challenge/hessians/calib && tar cf - $(for L in $(seq 0 63); do [ $((L % 4)) = 3 ] && continue; echo model.language_model.layers.$L.input.safetensors model.language_model.layers.$L.linear_attn.out_proj.input.safetensors; done)' | $DAD 'tar xf - -C /data/w299/in2/hess' && echo hess done
$COLO 'cd /data/work/hout27/hout-bn && tar cf - $(ls | grep "linear_attn")' | $DAD 'tar xf - -C /data/w299/in2/hout' && echo hout done
