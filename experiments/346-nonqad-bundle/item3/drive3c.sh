#!/bin/bash
# drive3c.sh (dad1) -- w346 item 1 x 3: speculation with the f16 state cache (state-cache-dtype: f16) on V1.1 2.50: acceptance length and tok/s vs the f32 'on' arm (v11-250-on), same prompts / seeds.
W=/data/w346; R=$W/res3; T=/data/w332/code/tools/run332.sh; F=/data/w332/models/qwen3.8-27b-exl3-v3.1-2.50bpw.rad
[ -e $R/v11-250-on-f16state/DONE ] || RES=$R $T $F v11-250-on-f16state greedy --extra "state-cache-dtype=f16" >> $W/logs/drive3c.log 2>&1
echo ALL DONE >> $W/logs/drive3c.log
