#!/bin/bash
# b6.sh (box2): n8 with its own addend and bias, the confirmed K 3 and K 4 constants, in a separate source copy; then the check step can run
cd /data/w490; while [ ! -e cnt.txt ] || ! grep -q CNTDONE cnt.log; do sleep 3; done   # the instruction counts read the old tree
tar xf n8d.tar -C m; F="-DKTQI_PKB=3 -DKTQI_LONG=20 -DKTQI_RING=1"
bash b3.sh n8c3 "$F -DKTQI_N8_C=0x2EC5Cu -DKTQI_N8_SU=false -DKTQI_N8_SC=false -DKTQI_N8_A=0x4A138Au -DKTQI_N8_B=0x556A70A1u -DKTQI_N8_D=0x81A2F1u -DKTQI_RBIAS=564" n8c3b "$F -DKTQI_N8_C=0x67504u -DKTQI_N8_SU=false -DKTQI_N8_SC=true -DKTQI_N8_A=0x7C7B9Fu -DKTQI_N8_B=0x20302u -DKTQI_N8_D=0x150000u -DKTQI_RBIAS=498" n8c4 "$F -DKTQI_N8_C=0xC2FE1u -DKTQI_N8_SU=false -DKTQI_N8_SC=false -DKTQI_N8_A=0x497FA0u -DKTQI_N8_B=0x499BBA37u -DKTQI_N8_D=0x568005u -DKTQI_RBIAS=463" > b6.log 2>&1
