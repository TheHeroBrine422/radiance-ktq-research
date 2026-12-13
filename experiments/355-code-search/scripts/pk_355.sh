#!/bin/bash
# lead 12-13 (#355): packed-int8 GEMV (decode once, one sudot4 per 4 weights a row) vs today's GEMV at M = 1 / 4 / 8 / 16, + V = 1 LUT 4 / 8 / 16 KiB, dad1 card0
cd /data/w359b/355-code-search || exit 1
LOG=/data/w359b/lut1/pk.log
bash gpu/build.sh /data/w359b/lut1/pklist.txt > $LOG 2>&1 || { echo BUILD-FAILED >> $LOG; exit 1; }
HIP_VISIBLE_DEVICES=0 LOCK=/root/card0.lock bash gpu/run_bench.sh /data/w359b/lut1/pk.jsonl reps=50 Ks=2,3,4,5 benches=c1,c4,c8,c16,c4p,c8p,c16p,prefill >> $LOG 2>&1
echo "PK DONE rc=$?" >> $LOG
