#!/bin/bash
# b8.sh (box2): the final K 3 and K 4 n8 codes as the handoff gives them (D folded into B, even bias), and the K 3 code in a 24-bit window; then n8chk3 in line
cd /data/w490; F="-DKTQI_PKB=3 -DKTQI_RING=1 -DKTQI_N8_SU=false -DKTQI_N8_SC=false"
bash b3.sh n8f3 "$F -DKTQI_LONG=20 -DKTQI_N8_C=0x2EC5Cu -DKTQI_N8_A=0x4A138Au -DKTQI_N8_B=0x540E298Bu -DKTQI_RBIAS=564" n8f4 "$F -DKTQI_LONG=20 -DKTQI_N8_C=0xC2FE1u -DKTQI_N8_A=0x497FA0u -DKTQI_N8_B=0xEA9B3857u -DKTQI_RBIAS=464" > b8.log 2>&1
python3 - <<'P'
import os
p="gx/steps.txt"; s=[l for l in open(p).read().split("\n") if l and not l.startswith(("s20\t","n8chk3\t"))]
s.append("n8chk3\tcd /data/w490/b3; v/bench check --v n8f3=v/n8f3.so:8 --v n8f4=v/n8f4.so:8 --v n8f3r1=v/n8f3.so:1 --v n8f4r1=v/n8f4.so:1 --K 2,2.5,3,3.5,4"); open(p+".t","w").write("\n".join(s)+"\n"); os.rename(p+".t",p)
P
