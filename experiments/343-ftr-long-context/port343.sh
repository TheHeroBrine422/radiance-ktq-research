#!/bin/bash
# port343.sh (w343) -- the port's GPU checks on one card pair (run through pair343.sh: ROCR_VISIBLE_DEVICES = the pair), in order; each step skipped when done.
#   eq-ref / eq-new : equivalence. Same flags (finals path: --split-layers 32, buffered KV, --cap 262144, Q 1024, V 4, seed 1001, legacy mix), the sp4 tensors
#                     freed but FROZEN (--free-lr 0) and every trunk scale trained at V1.1's lr 2.5e-4, 4 steps: eq-ref = qad323 (on-card fp32 masters, qad220's
#                     own w225 loop = the finals trainer's loop), eq-new = qad343 (host offload, its own loop). Pass: train KL per step equal (bitwise or
#                     rounding-level, |rel| <= 1e-5), gnorm rel <= 1e-4.
#   probe-q<Q>-d<D> : memory / speed of the FTR arm's path (sp4 host offload, V 1) at gradient window Q and synthetic depth D (--depth-test), 2-3 steps.
set -u
R="/data/q27/venv/bin/python /data/q27/w343/code/experiments/343-ftr-long-context/run343.py"
EQ="--seed 1001 --Q 1024 --V 4 --add= --scales-lr 2.5e-4 --free-lr 0 --max-steps 4"
$R train eq-ref --mode ref $EQ
$R train eq-new --mode ftr $EQ
$R train probe-q16384-d0 --Q 16384 --max-steps 3 --seed 1001
$R train probe-q16384-d229376 --Q 16384 --max-steps 2 --depth-test 229376 --seed 1001
$R train probe-q32768-d0 --Q 32768 --max-steps 2 --seed 1001 && \
$R train probe-q32768-d229376 --Q 32768 --max-steps 2 --depth-test 229376 --seed 1001
exit 0
