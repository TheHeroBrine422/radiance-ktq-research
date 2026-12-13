#!/bin/bash
export PATH=/opt/rocm/bin:$PATH
cd /data/w361
for rate in 2.5 3.5 2.125; do
for round in 1 2 3; do
for v in build build-c1 build-c2; do
  echo "## rate $rate round $round $v"
  flock /root/card0.lock env HIP_VISIBLE_DEVICES=0 ./build/plugins/ktqi/bench_twopass $v/radiance_home/kernels/ktqi.so --rate $rate --m 1,4,8 --modes a8q --cold --reps 200 --shapes gate_up,down,attn_k,gdn_qkv 2>&1 | grep -E "a8q"
done; done; done
echo ALLDONE
export PATH=/opt/rocm/bin:$PATH
cmake -S src -B build -G Ninja -DCMAKE_PREFIX_PATH=/data/w361/sdk260 -DCMAKE_BUILD_TYPE=Release -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_BAILING=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_HY4=OFF -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_QUANT=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1201 > cfg.log 2>&1
tail -n 15 cfg.log
