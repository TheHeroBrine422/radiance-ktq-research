#!/bin/bash
# winv343.sh (w343) -- the window-invariance reads on one card ($CARD): the same two calib docs (33,194 / 38,916 tokens) read in 1,024-token segments twice
# (the run-to-run floor) and in 16,384-token segments, sdpa enable_gqa (the one-card read of > 16k docs needs it); then the port verdict (eqcheck343.py)
R="/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/run343.py"
WV="--read-gqa --sets calibL --set-def calibL=/data/q27/challenge/golden/calib@/data/q27/w343/in/winv-docs.json --card $CARD"
$R read winv-q1024 $WV --read-Q 1024
$R read winv-q16384 $WV --read-Q 16384
$R read winv-q1024b $WV --read-Q 1024
/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/eqcheck343.py
exit 0
