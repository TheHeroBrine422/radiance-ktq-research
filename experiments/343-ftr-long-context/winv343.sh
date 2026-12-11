#!/bin/bash
# winv343.sh (w343) -- the window-invariance reads on one card ($CARD): two calib qad-pool docs of 14,980 / 15,789 tokens (464 wildchat, 511 openthoughts3; one
# card cannot hold the 25.4 GiB student + a 33k-39k doc's read: OOM 12-11) read in 1,024-token segments twice (the run-to-run floor) and in 8,192- and 16,384-token
# segments (at 16k each doc is one segment); then the port verdict (eqcheck343.py)
R="/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/run343.py"
WV="--read-gqa --sets calibL --set-def calibL=/data/q27/challenge/golden/calib@/data/q27/w343/in/winv-docs2.json --card $CARD"
$R read winv2-q1024 $WV --read-Q 1024
$R read winv2-q8192 $WV --read-Q 8192
$R read winv2-q16384 $WV --read-Q 16384
$R read winv2-q1024b $WV --read-Q 1024
/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/eqcheck343.py
exit 0
