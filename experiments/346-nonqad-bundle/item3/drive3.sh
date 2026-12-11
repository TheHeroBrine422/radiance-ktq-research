#!/bin/bash
# drive3.sh (dad1) -- w346 item 3: speculation on vs off at c1 per category, w332's harness, greedy thinking-off, 180 prompts.
# off = `num-speculative-tokens: 0`. Restartable (run332.py skips finished prompts; a DONE tag is skipped here).
W=/data/w346; R=$W/res3; mkdir -p $R $W/logs
T=/data/w332/code/tools/run332.sh
run() { # TAG FILE EXTRA
  [ -e $R/$1/DONE ] && { echo "$1 done"; return; }
  RES=$R $T $2 $1 greedy ${3:+--extra "$3"} >> $W/logs/drive3.log 2>&1
}
run v11-250-off  /data/w332/models/qwen3.8-27b-exl3-v3.1-2.50bpw.rad "num-speculative-tokens=0"
run v11-250-on   /data/w332/models/qwen3.8-27b-exl3-v3.1-2.50bpw.rad ""
run v1-300-off   /data/w332/models/v1-3.00.rad "num-speculative-tokens=0"
run v1-300-on    /data/w332/models/v1-3.00.rad ""
echo ALL DONE >> $W/logs/drive3.log
