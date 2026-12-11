#!/bin/bash
# drive2.sh (dad1, card 0 behind /root/card0.lock) -- w346 item 2b / 2c: (1) bw346 (card / PCIe / zero-copy bandwidth), (2) keptn r0.6.3 `test_moe --bench` on expert-shaped routed GEMVs
# (gate_up + down, one launch pair per layer, hot weights and --cold 32 = 32 routings cycled so the experts are read cold) for M = 1, 4, 8, 16 tokens at rates K 2 / 2.25 / 2.5 / 3 / 3.5 / 4 (integer + fractional),
# shapes: Qwen3.5/Ornith/Qwen4-35B-A3B TP1 geometry (W512 D2048 256 experts top-8) and DS4.1-F expert-parallel geometry (W2304 D5120 384 experts top-6).
W=/data/w346; O=$W/res2; mkdir -p $O
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
T=$W/build-r063/plugins/ktqi/test_moe; KS=/data/w332/home-r063/kernels/ktqi.so
[ -s $O/bw346.txt ] || flock /root/card0.lock $W/code/bw346 > $O/bw346.part 2>&1 && mv $O/bw346.part $O/bw346.txt
for shape in "Qwen3.5/Ornith TP1 (K4.0)" "DS4.1-F EP (K3.0)"; do
  tag=$(echo "$shape" | tr -c 'A-Za-z0-9.\n' '_')
  for rate in 2 2.25 2.5 2.75 3 3.5 4 4.5; do
    for cold in 1 32; do
      f=$O/moe-$tag-r$rate-cold$cold.txt
      [ -s $f ] && continue
      flock /root/card0.lock $T $KS --bench --shapes "$shape" --tokens 1,4,8,16 --rate $rate --cold $cold > $f.part 2>&1 && mv $f.part $f
    done
  done
done
echo ALL DONE > $O/DONE
