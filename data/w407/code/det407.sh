#!/bin/bash
# det407.sh: determinism of the two-sided tool path (L3k, --hout), base vs new builds: repeats of the same command, byte compare
cd /data/w407; mkdir -p det; export LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
P=/data/w381/pack; KEY=model.language_model.layers.3.self_attn.k_proj; HN=model.language_model.layers.3.input
run() { local tag=$1 b=$2 K=$3; shift 3; flock /root/card0.lock $b/exl3v3_tool tensor --key $KEY --hname $HN --K $K --ckpt $P/ckpt --hess $P/hess --hout $P/hout \
   --scaled-hessian --sigma 0.005 --seed 0 --out det/$tag "$@" > det/$tag.jsonl 2> det/$tag.err; }
for i in 1 2; do
  run base-fast-$i build-base 1.5,2,2.5,5.5 --psp-mode 2
  run new-fast-$i build-new 1.5,2,2.5,5.5 --psp-mode 2
done
run base-k55-psp build-base 5.5 --psp; run base-k55-fast build-base 5.5 --psp-mode 2
run new-k55-psp build-new 5.5 --psp; run new-k55-fast build-new 5.5 --psp-mode 2
run base-k2-fast build-base 2 --psp-mode 2; run new-k2-fast build-new 2 --psp-mode 2
c() { for f in det/$1.k*; do g=${f/$1/$2}; cmp -s $f $g && echo "same $f $g" || echo "DIFF $f $g"; done; }
{ c base-fast-1 base-fast-2; c new-fast-1 new-fast-2; c base-fast-1 new-fast-1; c base-k55-psp base-k55-fast; c new-k55-psp new-k55-fast; c base-k55-psp new-k55-psp; c base-k2-fast new-k2-fast; c base-k2-fast base-fast-1; } > logs/det.log.part
mv logs/det.log.part logs/det.log
