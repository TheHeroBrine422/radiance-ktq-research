#!/bin/bash
# mk485.sh (box2, CPU, ~50 GB in $W/mix) -- the 27B test containers on the shipped KTQ-V1 2.50: I = ten IQ8R tensors whose group siblings stay mad, S = the same as bf16 splices, A = I + seven mad tensors at act f16,
# FF = every ffn tensor at act f16, FA = every tensor at act f16
W=/hero/q27/w485/mix; cd $W; export MODEL=/data/q27/models/qwen38-27b-bf16 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; PY="nice -n 10 /data/q27/venv/bin/python iq8r485.py"; B=/data/q27/queue/rel/host-emb/qwen3.8-27b-exl3-v3-2.50bpw.rad
[ -d $MODEL/bf16 ] && MODEL=$MODEL/bf16; [ -f $MODEL/model.safetensors.index.json ] || MODEL=$(dirname $(find -L $MODEL -name model.safetensors.index.json | head -1)); echo model $MODEL
I="blk.0.ssm_qkv blk.1.ssm_z blk.0.ffn_down blk.1.ffn_gate_up blk.3.attn_qg blk.7.attn_k blk.7.attn_v blk.63.attn_output blk.63.ffn_down blk.62.ssm_out"
F="blk.3.attn_v blk.11.attn_qg blk.2.ssm_qkv blk.2.ffn_gate_up blk.1.ssm_ab blk.15.attn_output blk.4.ffn_down"
s() { for x in $2; do echo $x.weight$1; done; }
$PY enc enc $(s "" "$I") || exit 1
FFN=$(for l in $(seq 0 63); do echo blk.$l.ffn_gate_up blk.$l.ffn_down; done)
ALL="$FFN $(for l in $(seq 0 63); do if [ $((l % 4)) = 3 ]; then echo blk.$l.attn_qg blk.$l.attn_k blk.$l.attn_v blk.$l.attn_output; else echo blk.$l.ssm_qkv blk.$l.ssm_z blk.$l.ssm_ab blk.$l.ssm_out; fi; done)"
[ -f I.rad ] || $PY mix $B I.rad enc $(s =iq8r "$I") || exit 1
[ -f S.rad ] || $PY mix $B S.rad enc $(s =bf16 "$I") || exit 1
[ -f A.rad ] || $PY mix $B A.rad enc $(s =iq8r "$I") $(s =f16 "$F") || exit 1
[ -f FF.rad ] || $PY mix $B FF.rad enc $(s =f16 "$FFN") || exit 1
[ -f FA.rad ] || $PY mix $B FA.rad enc $(s =f16 "$ALL") || exit 1
echo MKDONE
