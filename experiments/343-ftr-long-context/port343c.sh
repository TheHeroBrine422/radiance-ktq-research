#!/bin/bash
# port343c.sh (w343) -- what the gradient norm holds on each path (lead 12-11): eq-ref / eq-new's flags, 2 steps, through dbg343.py (per-group norms before each step)
set -u
rm -f /data/q27/w343/pair/HOLD_SOLO
R="/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/run343.py"
EQ="--seed 1001 --Q 1024 --V 4 --add= --scales-lr 2.5e-4 --free-lr 0 --max-steps 2 --dbg"
$R train dbg-ref --mode ref $EQ
$R train dbg-new --mode ftr $EQ
# the arms' layout at the worst depth (lead 12-11: max window per depth band): window 8k, V 2, both streams at 245,760 synthetic positions, deep states parked
$R train probe-q8192-v2-d245760 --Q 8192 --V 2 --state-card-gb 1 --max-steps 2 --depth-test 245760 --seed 1001
$R train probe-q12288-v1-d245760 --Q 12288 --V 1 --state-card-gb 1 --max-steps 2 --depth-test 245760 --seed 1001
exit 0
