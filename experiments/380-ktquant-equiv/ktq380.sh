#!/bin/bash
# ktq380.sh DEVICE_CARD VARIANT [TAGS...] : ktquant (exl3v3_tool tensor) on tensors380.txt, the same Hessians / H_out / sign vectors as ours380.sh.
# VARIANT: signs = tool built with the KTQ_SIGNS_DIR patch and our torch sign draws (isolates everything but the draw); own = unpatched, its own splitmix64 signs.
# Settings = v3.toml's equivalents: --scaled-hessian, sigma 0.005 on the layer-input group (q/k/v, GDN qkv/z) else 0.025, H_out bn1920 (sigma-out 0.01,
# refit weighted by it), tile CD 3 on attn q_proj only, measured drift, scale clamp, refit; K = shipped, 2, 3.375, 4 (a list in one process).
CARD=$1; V=$2; shift 2; W=/data/q27/w380
TOOL=$W/build/tool-signs/exl3v3_tool; [ "$V" = own ] && TOOL=$W/build/tool-rocm/exl3v3_tool
export ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib
grep -v '^#' $W/code/experiments/380-ktquant-equiv/tensors380.txt | while read tag key sk; do
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "$tag"; then continue; fi
  hname=$(python3 - $key <<PY
import sys; k=sys.argv[1]; p=k.split('.')
l=int(p[3]); sfx=".".join(p[4:])
full = l%4==3
if sfx in ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","linear_attn.in_proj_qkv","linear_attn.in_proj_z"): print(f"model.language_model.layers.{l}.input")
elif sfx=="self_attn.o_proj": print(f"model.language_model.layers.{l}.self_attn.o_proj.input")
elif sfx=="linear_attn.out_proj": print(f"model.language_model.layers.{l}.linear_attn.out_proj.input")
elif sfx in ("mlp.gate_proj","mlp.up_proj"): print(f"model.language_model.layers.{l}.post_attention.input")
else: print(f"model.language_model.layers.{l}.mlp.down_proj.input")
PY
)
  sig=0.025; case $key in *self_attn.q_proj|*self_attn.k_proj|*self_attn.v_proj|*in_proj_qkv|*in_proj_z) sig=0.005;; esac
  cd=""; case $key in *self_attn.q_proj) cd="--tile-cd 3";; esac
  Ks=$(python3 - "$sk" <<PY
import sys
out=[]
for v in [sys.argv[1],"2","3.375","4"]:
    v="%g"%float(v)
    if v not in out: out.append(v)
print(",".join(out))
PY
)
  mkdir -p $W/ktq/$V/$tag
  [ "$V" = signs ] && export KTQ_SIGNS_DIR=$W/signs/$tag || unset KTQ_SIGNS_DIR
  echo "== $tag $key hname=$hname K=$Ks sigma=$sig $cd"
  $TOOL tensor --key $key --hname $hname --K $Ks --ckpt /data/q27/models/qwen38-27b-bf16 --hess /data/q27/challenge/hessians/calib \
     --hout /data/q27/w210/hout/bn1920 --scaled-hessian --sigma $sig $cd --seed ${SEEDOF:-0} --warm --out $W/ktq/$V/$tag/r \
     > $W/ktq/$V/$tag/tool.jsonl 2> $W/ktq/$V/$tag/tool.err || echo "FAILED $tag"
done
echo ALLDONE
