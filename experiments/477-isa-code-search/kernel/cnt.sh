#!/bin/bash
# cnt.sh (box2, compile only): n8 at L20 / L24, pkb's pair form and mad at L20; vector instructions a weight of the hot blocks (after the bench libraries of b5)
cd /data/w490; while ! grep -q BUILD_DONE b5.log; do sleep 3; done
P="-DKTQI_PKB=3"; nice ./build.sh mad "" n8L20 "$P -DKTQI_LONG=20" n8L24 "$P -DKTQI_LONG=24 -DKTQI_N8_C=0x00B5A887u -DKTQI_N8_SU=false -DKTQI_N8_SC=false" pkbL20 "-DKTQI_PKB=1 -DKTQI_PKB_A=0xCD521F53u -DKTQI_PKB_TYPE=4 -DKTQI_LONG=20" mad20 "-DKTQI_LONG=20" > cnt.log 2>&1
nice python3 pw.py mad mad20 pkbL20 n8 n8L20 n8L24 v2mad v2dot v2sub > cnt.txt 2>&1; echo CNTDONE >> cnt.log
