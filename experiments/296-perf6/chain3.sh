#!/bin/bash
# w296 chain3.sh -- box2, after chain2: FV-A3 (the fixed build, `w-*` tags) TP1 on cards 3 / 2 in parallel: lp at MBT 2048 / 128, then 4 + 4
# interleaved pairs of 8k / 32k prefill (2.00) and 2 + 2 (4.00), DFlash2 on one pair. (chain2's `v-fv-*` rows ran with FV-A3 off: A/A.)
cd /data/q27/w296
while ! grep -q CHAIN2 logs/chain2.log 2>/dev/null; do sleep 30; done
bash runspeed.sh list-fv2A.txt > logs/fv2A.log 2>&1 &
bash runspeed.sh list-fv2B.txt > logs/fv2B.log 2>&1 &
wait
echo CHAIN3 DONE
