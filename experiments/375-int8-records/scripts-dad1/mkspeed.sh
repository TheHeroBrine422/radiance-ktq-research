#!/bin/bash
# w375 mkspeed.sh: the speed pair on dad1's 16 GB card -- the V1 2.50 with the shipped 7.00's s7ab groups as stored (mad K7 / K7.5
# records, transplanted from donor-s7-7.00.rad) vs the same groups as int8 records (RTN stock form)
cd /data/w375
B=/data/w299/rad/qwen3.8-27b-exl3-v3-2.50bpw.host-emb.rad
N=$(awk '$1=="s7ab"{$1="";print}' code/sets375.txt)
[ -f rel/mad-s7.rad ] || nice python3 -I code/int8rec375.py transplant $B rel/mad-s7.rad rel/donor-s7-7.00.rad $N || exit 1
[ -f rel/i8-s7.rad ] || nice python3 -I code/int8rec375.py pack $B rel/i8-s7.rad enc-rtn $N || exit 1
echo MKSPEED
