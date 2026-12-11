#!/bin/bash
# drive3b.sh (dad1) -- w346 item 3: the V1.1 3.00 container (HF Hero422/qwen3.8-27b-exl3-v3-rad v3.1-qad/host-embed), spec off / on. Waits for the download.
W=/data/w346; R=$W/res3; T=/data/w332/code/tools/run332.sh; F=$W/models/qwen3.8-27b-exl3-v3.1-3.00bpw.rad
while [ ! -s $F ]; do sleep 20; done
run() { [ -e $R/$1/DONE ] && return; RES=$R $T $F $1 greedy ${2:+--extra "$2"} >> $W/logs/drive3b.log 2>&1; }
run v11-300-off "num-speculative-tokens=0"
run v11-300-on ""
echo ALL DONE >> $W/logs/drive3b.log
