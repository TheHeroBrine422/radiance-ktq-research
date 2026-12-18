#!/bin/bash
# stream_inputs.sh -- colo -> VM pipe -> dad1 (box2's forward runs at ~3 MB/s; colo ~50 MB/s): attention weights (extract_attn.py), their calib input Hessians and H_out (bn)
# into /data/w299/in/{ckpt,hess,hout}
COLO=/workspace/rad-local/bin/ssh-r640.sh
DAD=/workspace/rad-local/bin/ssh-dad1.sh
$DAD 'mkdir -p /data/w299/in/ckpt /data/w299/in/hess /data/w299/in/hout'
$COLO 'cd /data/work/w299/ckpt-attn && tar cf - model.safetensors' | $DAD 'tar xf - -C /data/w299/in/ckpt' && echo ckpt done
$COLO 'cd /data/challenge/hessians/calib && tar cf - $(for L in $(seq 3 4 63); do echo model.language_model.layers.$L.input.safetensors model.language_model.layers.$L.self_attn.o_proj.input.safetensors; done)' | $DAD 'tar xf - -C /data/w299/in/hess' && echo hess done
$COLO 'cd /data/work/hout27/hout-bn && tar cf - $(ls | grep "\.self_attn\.")' | $DAD 'tar xf - -C /data/w299/in/hout' && echo hout done
