#!/bin/bash
# ptest381.sh CARD -- (box2) libktquant.so's recipe against exl3v3_tool tensor and against the c7c74eb plugin, byte for byte (ktq_plugin_smoke), under the card lock.
#  P1 block_order=off, no hout          new plugin == old plugin (the one-sided path is unchanged)
#  P2 hout=DIR scaled_hessian=1 block_order=off   plugin == tool --hout --block-order off   (the two-sided recipe is the tool's)
#  P3 default block_order (auto)        plugin == tool (auto) on a reader; == block_order=off on a writer; != off on a reader
#  P4 stacked gate_up + hout            plugin runs; its gate half == tool's gate (same seed)
set -u
# box2 (default): ptest381.sh 1.   dad1: BOX=dad1 ptest381.sh   (card lock /root/card0.lock, builds under /data/w381)
CARD=${1:-0}; V=${V:-/data/q27/w381}
if [ "${BOX:-box2}" = dad1 ]; then V=/data/w381; LOCKF=/root/card0.lock; PY=python3; S=$V/build/ktq_plugin_smoke; NEW=$V/plugin-new/libktquant.so; OLD=$V/plugin-old/libktquant.so; TOOL=$V/build-mine/exl3v3_tool; CARD=0
else LOCKF=/data/q27/locks/card$CARD.lock; PY=/data/q27/venv/bin/python; S=$V/build/ktq_plugin_smoke; NEW=$V/build/plugin/libktquant.so; OLD=/data/q27/w380/build/plugin/libktquant.so; TOOL=$V/build/tool-stock/exl3v3_tool; fi
if [ -z "${HAVE_LOCK:-}" ]; then exec flock $LOCKF env HAVE_LOCK=1 bash "$0" "$@"; fi
P=$V/pack; T=$V/ptest; mkdir -p $T; L=model.language_model.layers
export ROCR_VISIBLE_DEVICES=$CARD HIP_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib
echo START $(date +%T); uptime
[ -f $T/w/L10gu.f32 ] || $PY $V/code/experiments/381-ktquant-117/ptest_extract381.py $T/w
shape() { $PY -c "
from safetensors import safe_open; import sys
s = safe_open(sys.argv[1], 'pt').get_slice(sys.argv[2] + '.weight').get_shape(); print(s[0], s[1])" $P/ckpt/model.safetensors $1; }
same_tool() { cmp -s $1.record.u32 $2.k$3.record.u32 && cmp -s $1.suh.f16 $2.k$3.suh.f16 && cmp -s $1.svh.f16 $2.k$3.svh.f16; }
same() { cmp -s $1.record.u32 $2.record.u32 && cmp -s $1.suh.f16 $2.suh.f16 && cmp -s $1.svh.f16 $2.svh.f16; }
for spec in "L7v blk.7.attn_v.weight $L.7.self_attn.v_proj $L.7.input 0.005 2.5" "L39o blk.39.attn_o.weight $L.39.self_attn.o_proj $L.39.self_attn.o_proj.input 0.025 2.375"; do
  read tag wn key hn sg K <<< "$spec"
  read n k <<< "$(shape $key)"
  echo "== $tag $wn [$n x $k] K=$K sigma=$sg"
  W=$T/w/$tag.f32; O=$T/$tag; mkdir -p $O
  C="hess=$P/hess scaled_hessian=1 sigma_reg=$sg k=$K seed=7 device=0"
  $S $OLD $wn $n $k $W $O/old $C || echo FAIL
  $S $OLD $wn $n $k $W $O/old2 $C || echo FAIL
  same $O/old $O/old2 && echo "  P0 old plugin run twice: IDENTICAL" || echo "  P0 old plugin run twice: DIFFERENT (run-to-run nondeterminism of c7c74eb on this tensor)"
  $S $NEW $wn $n $k $W $O/new_off $C block_order=off || echo FAIL
  same $O/old $O/new_off && echo "  P1 new(block_order=off) == old plugin: IDENTICAL" || echo "  P1 new(block_order=off) == old plugin: DIFFERENT"
  $S $NEW $wn $n $k $W $O/new_off2 $C block_order=off || echo FAIL
  same $O/new_off $O/new_off2 && echo "  P1 new plugin run twice: IDENTICAL" || echo "  P1 new plugin run twice: DIFFERENT"
  $S $NEW $wn $n $k $W $O/new_hout_off $C hout=$P/hout block_order=off || echo FAIL
  $TOOL tensor --key $key --hname $hn --K $K --ckpt $P/ckpt --hess $P/hess --hout $P/hout --scaled-hessian --sigma $sg --seed 7 --block-order off --out $O/tool_hout_off > $O/tool_hout_off.json || echo FAIL
  same_tool $O/new_hout_off $O/tool_hout_off $K && echo "  P2 plugin hout (order off) == tool --hout: IDENTICAL" || echo "  P2 plugin hout (order off) == tool --hout: DIFFERENT"
  $S $NEW $wn $n $k $W $O/new_hout_auto $C hout=$P/hout || echo FAIL
  $TOOL tensor --key $key --hname $hn --K $K --ckpt $P/ckpt --hess $P/hess --hout $P/hout --scaled-hessian --sigma $sg --seed 7 --out $O/tool_hout_auto > $O/tool_hout_auto.json || echo FAIL
  same_tool $O/new_hout_auto $O/tool_hout_auto $K && echo "  P3 plugin hout (default order) == tool (auto): IDENTICAL" || echo "  P3 plugin hout (default order) == tool (auto): DIFFERENT"
  same $O/new_hout_auto $O/new_hout_off && echo "  P3 default order == order off: IDENTICAL (expected for a writer)" || echo "  P3 default order == order off: DIFFERENT (expected for a reader)"
  grep -o '"block_order":[a-z]*' $O/tool_hout_auto.json | head -1
done
echo "== P4 stacked gate_up + hout (L10)"
O=$T/L10gu; mkdir -p $O
$S $NEW blk.10.ffn_gate_up.weight 34816 5120 $T/w/L10gu.f32 $O/new hess=$P/hess scaled_hessian=1 sigma_reg=0.025 k=2.125 seed=7 hout=$P/hout block_order=off device=0 || echo FAIL
$TOOL tensor --key $L.10.mlp.gate_proj --hname $L.10.post_attention.input --K 2.125 --ckpt $P/ckpt --hess $P/hess --hout $P/hout --scaled-hessian --sigma 0.025 --seed 7 --block-order off --out $O/tool > $O/tool.json || echo FAIL
python3 - $O/new.record.u32 $O/tool.k2.125.record.u32 <<PY
import numpy as np, sys
a = np.fromfile(sys.argv[1], dtype=np.uint32); b = np.fromfile(sys.argv[2], dtype=np.uint32)
# the stacked record: the gate rows' table rows, then the up rows'
print("  P4 stacked gate half == tool gate:", "IDENTICAL" if np.array_equal(a[:b.size], b) else "DIFFERENT", a.size, b.size)
PY
echo END $(date +%T)
