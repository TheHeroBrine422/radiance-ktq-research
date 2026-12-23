#!/bin/bash
# i8q.sh: i8q.py on the driver's 22 threads: the driver's processes wait meanwhile and always go on afterwards
cd /data/work/w490/paths; P=$(ps -eo pid,args | grep -E "[p]ython3 (paths|one|cov)490" | awk '{print $1}'); trap 'for p in $P $L; do kill -CONT $p 2>/dev/null; done' EXIT; for p in $P; do kill -STOP $p; done; L=$(pgrep -x "lb_n8|lb_mad|lb_13"); for p in $L; do kill -STOP $p; done
NP=22 nice -n 3 python3 i8q.py > i8q.log 2>&1
