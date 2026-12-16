#!/bin/bash
# run_encspeed381.sh OUTDIR  -- (dad1, idle card) encode time of exl3v3_tool tensor per variant on 3 27B tensors at K 4 (integer), 2.5, 3.375 (fractional), warm (--warm),
# mirrored A B C C B A: A = H_out (two-sided) + #117 default, B = no H_out (the one-sided path), C = H_out with --block-order off (readers only).
# The tool's JSON has the stage seconds (quantize = the encode, prep, gscale, factor, viterbi, feedback, cd, refit, pack) and, separately, oracle_decode + record_proxy
# (the CPU oracle / proxy-error step: what rad-convert's error report does; --no-error skips it). Holds the card lock throughout.
O=${1:-/data/w381/encspeed}; mkdir -p $O; P=/data/w381/pack; L=model.language_model.layers
TOOL=${TOOL:-/data/w381/build-mine/exl3v3_tool}
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
exec flock /root/card0.lock bash -c "
echo START \$(date +%T); uptime
run() {  # variant tag key hname sigma
  v=\$1; tag=\$2; key=\$3; hn=\$4; sg=\$5; n=\$6
  case \$v in A) x=\"--hout $P/hout\";; B) x=\"\";; C) x=\"--hout $P/hout --block-order off\";; esac
  $TOOL tensor --key \$key --hname \$hn --K 4,2.5,3.375 --warm --ckpt $P/ckpt --hess $P/hess \$x --scaled-hessian --sigma \$sg --seed 7 > $O/\$tag.\$v.\$n.jsonl 2> $O/\$tag.\$v.\$n.err
}
for pass in 1 2; do
  if [ \$pass = 1 ]; then order='A B C'; else order='C B A'; fi
  for v in \$order; do
    run \$v L10gate $L.10.mlp.gate_proj $L.10.post_attention.input 0.025 \$pass
    run \$v L10qkv $L.10.linear_attn.in_proj_qkv $L.10.input 0.005 \$pass
    run \$v L39o $L.39.self_attn.o_proj $L.39.self_attn.o_proj.input 0.025 \$pass
    echo done pass\$pass \$v \$(date +%T)
  done
done
uptime; echo END"
