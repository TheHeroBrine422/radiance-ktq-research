#!/bin/bash
# drive2b.sh (dad1) -- w346 item 2c, the DS4.1-F expert-parallel shape (W2304 D5120, 384 experts, top-6; 5 GB of expert tables at K3) at rates 2 / 3 / 4 hot and K3 cold (reduced from drive2.sh's 8 rates x 2 for time)
W=/data/w346; O=$W/res2
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
T=$W/build-r063/plugins/ktqi/test_moe; KS=/data/w332/home-r063/kernels/ktqi.so
shape="DS4.1-F EP (K3.0)"; tag=$(echo "$shape" | tr -c 'A-Za-z0-9.\n' '_')
for cfg in "3 1" "2 1" "4 1" "3 32"; do
  set -- $cfg; rate=$1; cold=$2; f=$O/moe-$tag-r$rate-cold$cold.txt
  [ -s $f ] && continue
  flock /root/card0.lock $T $KS --bench --shapes "$shape" --tokens 1,4,8,16 --rate $rate --cold $cold > $f.part 2>&1 && mv $f.part $f
done
echo ALL DONE > $O/DONE2B
