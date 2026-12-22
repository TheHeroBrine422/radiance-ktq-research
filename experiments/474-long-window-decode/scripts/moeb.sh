#!/bin/bash
# routed MoE bench: window and chain against today's build, interleaved in 2 rounds a hold
cd /data/w487/pt; export LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0
[ "$1" = held ] || { flock /root/card0.lock timeout 580 ../moeb.sh held > ../moeb.$2.log 2>&1; exit; }
for r in 1 2 3; do for k in 2.5 3; do for v in 16 24 R24 R20; do echo "## $v K$k round $r"; timeout 60 t16/test_moe t$v/ktqi.so --bench --mode auto --shapes "NemoChonk-95B" --tokens 1,4,16,64,2048 --rate $k --cold 16; done; done; done
