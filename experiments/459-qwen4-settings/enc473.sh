#!/bin/bash
# enc473.sh CARD WHAT ... -- encode473.py per layer (or `head`), the card's lock taken per item and left free for a moment in between
W=/hero/q27/w473; C=$1; shift; export LD_LIBRARY_PATH=/opt/rocm/lib OMP_NUM_THREADS=8 OMP_WAIT_POLICY=passive ROCR_VISIBLE_DEVICES=$C; unset HIP_VISIBLE_DEVICES
for x in "$@"; do [ -e $W/STOP ] && exit; ( flock 7; nice -n 5 /data/q27/venv/bin/python $W/code/encode473.py /hero/q27/w387/ckpt-q4 $W/cap $W/enc $x >> $W/logs/enc-$C.log 2>&1; rc=$?; echo "$(TZ=America/Chicago date +'%F %T CT') enc card $C $x rc=$rc" >> $W/logs/events.log ) 7>/data/q27/locks/card$C.lock; sleep 5; done
