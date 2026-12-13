#!/bin/bash
# mkhome.sh: home (stock 2.9.0 plugins + this build's ktqi.so / qwen35_ktq.so) and home-base (keptn main's, w371's build of 163ff57 =
# 3d14f8c's code)
cd /data/w375
S=/data/w366/sdk290/share/radiance
for h in home home-base; do
  mkdir -p $h/kernels $h/architectures
  for f in $S/kernels/*.so; do ln -sfn $f $h/kernels/; done
  for f in $S/architectures/*.so; do ln -sfn $f $h/architectures/; done
done
cp build/radiance_home/kernels/ktqi.so home/kernels/; cp build/radiance_home/architectures/qwen35_ktq.so home/architectures/
cp /data/w371/home-base/kernels/ktqi.so home-base/kernels/; cp /data/w371/home-base/architectures/qwen35_ktq.so home-base/architectures/
md5sum home*/kernels/ktqi.so home*/architectures/qwen35_ktq.so
