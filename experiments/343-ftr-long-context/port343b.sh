#!/bin/bash
# port343b.sh (w343) -- the window-invariance reads + the equivalence check's run-to-run floor: eq-ref2 / eq-new2 = eq-ref / eq-new repeated with the same flags (port343.sh found the
# fixed eval's 2,048-token docs and the step-1 gradient norm differing between eq-ref and eq-new while the step-1 train KL is bitwise equal: Triton autotune
# in the FLA GDN kernels picks configs by timing, so the finals path is not bitwise reproducible run to run; the floor tells whether eq-new is within it).
set -u
R="/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/run343.py"
EQ="--seed 1001 --Q 1024 --V 4 --add= --scales-lr 2.5e-4 --free-lr 0 --max-steps 4"
$R train eq-ref2 --mode ref $EQ
$R train eq-new2 --mode ftr $EQ
# the window-invariance reads (one card: this job's own), Q 1024 twice (the run-to-run floor) and Q 16384; then the verdict
WV="--read-gqa --sets calibL --set-def calibL=/data/q27/challenge/golden/calib@/data/q27/w343/in/winv-docs.json --card $CARD"
$R read winv-q1024 $WV --read-Q 1024
$R read winv-q16384 $WV --read-Q 16384
$R read winv-q1024b $WV --read-Q 1024
/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/eqcheck343.py
# window 8k: memory / speed (Q 16k ran at ~130 positions/s with card B's reserved memory at 31 of 31.9 GiB)
$R train probe-q8192-d0 --Q 8192 --V 2 --max-steps 3 --seed 1001
$R train probe-q8192-d229376 --Q 8192 --V 2 --max-steps 2 --depth-test 229376 --seed 1001
exit 0
