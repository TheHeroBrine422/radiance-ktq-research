#!/bin/bash
# side.sh K PID: one rate beside a running uu490 (22 threads); when both are done the driver goes on
cd /data/work/w490/paths; ./climbuu.sh 22 20 $1 36 1000 >> climb.log 2>&1; NP=22 python3 uu490.py 20 $1 >> uu.log 2>&1 || echo "FAILED uu 20 $1" >> uu.log
while kill -0 $2 2> /dev/null; do sleep 2; done; exec setsid nohup ./drv2.sh > /dev/null 2>&1
