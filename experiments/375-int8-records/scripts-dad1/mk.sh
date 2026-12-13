#!/bin/bash
# w375 mk.sh: the t25 int8 container (RTN stock-form codes) and its dequantised-bf16 splice from the V1 2.50 host-emb container, then check
cd /data/w375; mkdir -p rel
B=/data/w299/rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad
N=$(awk '$1=="s7"||$1=="t25extra"{$1="";print}' code/sets375.txt | tr '\n' ' ')
[ -f rel/i8-t25.rad ] || nice python3 -I code/int8rec375.py pack $B rel/i8-t25.rad enc-rtn $N || exit 1
[ -f rel/sp-t25.rad ] || nice python3 -I code/int8rec375.py splice $B rel/sp-t25.rad enc-rtn $N || exit 1
nice python3 -I code/int8rec375.py check $B rel/i8-t25.rad rel/sp-t25.rad $N > rel/check-t25.json; cat rel/check-t25.json
echo MKDONE
