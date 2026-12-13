#!/bin/bash
# lead 12-13 (#355): GPU timing of V = 1 LUT codes (4 / 8 / 16 KiB tables, GF2-cost proxy) vs mad and the V = 2 LUT, dad1 card0 (own binary)
cd /data/w359b/355-code-search || exit 1
while pgrep -x hipcc > /dev/null; do sleep 10; done
bash gpu/build.sh ../lut1/list.txt ../lut1/bin > ../lut1/run.log 2>&1 || { echo BUILD-FAILED >> ../lut1/run.log; exit 1; }
cd ../lut1/bin && flock /root/card0.lock env HIP_VISIBLE_DEVICES=0 ./bench355 out=/data/w359b/lut1/times.jsonl reps=50 Ks=2,3,4 >> ../run.log 2>&1
echo "LUT1GPU DONE rc=$?" >> /data/w359b/lut1/run.log
