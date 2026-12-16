#!/bin/bash
# speed380.sh CARD : back-to-back per-tensor timing at K 2.5 and 4 on one card: ours (rxq quant, production settings, --no-prof so no stage syncs; the wall inside the
# process, model + kernel start-up excluded, 2nd of 2 tensors-in-process not needed: one process per K list) and ktquant (tool --warm: the first rate once before timing).
# Both with the same Hessians / H_out / settings as ours380.sh / ktq380.sh. uptime logged. Output W/speed/.
CARD=$1; W=/data/q27/w380; source $W/env380.sh; export ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
mkdir -p $W/speed; uptime > $W/speed/uptime.txt
L=model.language_model.layers
for spec in "attn_qg:$L.3.self_attn.q_proj:$L.3.input:0.005" "attn_k:$L.3.self_attn.k_proj:$L.3.input:0.005" "ssm_qkv:$L.10.linear_attn.in_proj_qkv:$L.10.input:0.005" \
            "ssm_z:$L.10.linear_attn.in_proj_z:$L.10.input:0.005" "attn_output:$L.39.self_attn.o_proj:$L.39.self_attn.o_proj.input:0.025" \
            "ssm_out:$L.20.linear_attn.out_proj:$L.20.linear_attn.out_proj.input:0.025" "ffn_gate:$L.10.mlp.gate_proj:$L.10.post_attention.input:0.025" \
            "ffn_down:$L.10.mlp.down_proj:$L.10.mlp.down_proj.input:0.025"; do
  IFS=: read fam key hname sig <<< "$spec"
  cd=""; [ $fam = attn_qg ] && cd="--tile-cd 3"
  for rep in 1 2; do
    # ours: K 2.5 then 4 in one process: the first (cold: kernel load) is not the timing, so list K 2.5,2.5,4 would skip the cache; use distinct outputs per rep
    python -m rxq quant --keys $key -K 2.5,4 --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib --hout /data/q27/w210/hout/bn1920 \
        -o "$W/speed/ours/$fam.r$rep.K{K}" --device 0 --seed-offset 0 --no-prof > $W/speed/ours.$fam.r$rep.log 2>&1
    $W/build/tool-rocm/exl3v3_tool tensor --key $key --hname $hname --K 2.5,4 --warm --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib \
        --hout /data/q27/w210/hout/bn1920 --scaled-hessian --sigma $sig $cd --seed 0 > $W/speed/ktq.$fam.r$rep.jsonl 2> $W/speed/ktq.$fam.r$rep.err
  done
done
uptime >> $W/speed/uptime.txt; echo SPEED DONE
