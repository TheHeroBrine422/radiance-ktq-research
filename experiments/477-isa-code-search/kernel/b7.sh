#!/bin/bash
# b7.sh (box2): b6's three codes again with the check's int8 reference at the code's own bias, then n8chk2 back in line
cd /data/w490; tar xf n8d.tar -C m; F="-DKTQI_PKB=3 -DKTQI_LONG=20 -DKTQI_RING=1"
bash b3.sh n8c3 "$F -DKTQI_N8_C=0x2EC5Cu -DKTQI_N8_SU=false -DKTQI_N8_SC=false -DKTQI_N8_A=0x4A138Au -DKTQI_N8_B=0x556A70A1u -DKTQI_N8_D=0x81A2F1u -DKTQI_RBIAS=564" n8c3b "$F -DKTQI_N8_C=0x67504u -DKTQI_N8_SU=false -DKTQI_N8_SC=true -DKTQI_N8_A=0x7C7B9Fu -DKTQI_N8_B=0x20302u -DKTQI_N8_D=0x150000u -DKTQI_RBIAS=498" n8c4 "$F -DKTQI_N8_C=0xC2FE1u -DKTQI_N8_SU=false -DKTQI_N8_SC=false -DKTQI_N8_A=0x497FA0u -DKTQI_N8_B=0x499BBA37u -DKTQI_N8_D=0x568005u -DKTQI_RBIAS=463" pkb "-DKTQI_PKB=1" > b7.log 2>&1
grep -q FAIL b7.log || { mv gx/st/n8chk2.log gx/st/n8chk2_oldref.log; sed -i 's#--v n8c4=v/n8c4.so:4#--v n8c4=v/n8c4.so:4 --v pkb=v/pkb.so#' gx/steps.txt; rm -f gx/st/n8chk2.fail; }
for c in 1 3; do p=$(cat gx/drv$c.pid); kill -0 $p 2>/dev/null || (cd gx; setsid nohup ./drv.sh $c > drv$c.log 2>&1 < /dev/null &); done
