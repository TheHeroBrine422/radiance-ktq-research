#!/bin/bash
# run507.sh NAME -- one ftr507 arm (cfg/NAME.json -> runs/NAME, logs/NAME.log) or `check` (check507.py), on the card labq gives.
set -e; cd /hero/q27/w507; N=$1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
if [ "$N" = check ]; then exec /data/q27/venv/bin/python code/check507.py runs/check.json > logs/check.log 2>&1; fi
mkdir -p runs/$N; exec /data/q27/venv/bin/python code/ftr507.py code/cfg/$N.json runs/$N > logs/$N.log 2>&1
