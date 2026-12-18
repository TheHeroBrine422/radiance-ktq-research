#!/bin/bash
# os407.sh: one-sided (no H_out) psp=fast records, base vs new build, and history dependence (K 2.5 alone vs after K 2)
cd /data/w407; mkdir -p os; export LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
P=/data/w381/pack; KEY=model.language_model.layers.10.mlp.down_proj; HN=model.language_model.layers.10.mlp.down_proj.input
run() { local tag=$1 b=$2 K=$3; shift 3; [ -s os/$tag.jsonl ] && return; flock /root/card0.lock $b/exl3v3_tool tensor --key $KEY --hname $HN --K $K --ckpt $P/ckpt --hess $P/hess \
   --scaled-hessian --sigma 0.025 --seed 0 --out os/$tag "$@" > os/$tag.jsonl.part 2> os/$tag.err; mv os/$tag.jsonl.part os/$tag.jsonl; }
run base-a build-base 2.5 --psp-mode 2
run new-a build-new 2.5 --psp-mode 2
run new-b build-new 2,2.5 --psp-mode 2
run base-b build-base 2,2.5 --psp-mode 2
run base-off build-base 2.5
run new-off build-new 2.5
c() { cmp -s os/$1.k2.5.record.u32 os/$2.k2.5.record.u32 && echo "same $1 $2" || echo "DIFF $1 $2"; }
{ c base-a new-a; c new-a new-b; c base-a base-b; c base-b new-b; c base-off new-off; grep -ho '"K":[0-9.]*,.\{0,0\}\|"proxy_record":[0-9.e-]*' os/*.jsonl | paste - - ; } > logs/os.log.part
mv logs/os.log.part logs/os.log
