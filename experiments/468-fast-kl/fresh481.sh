#!/bin/bash
# fresh481.sh (box2, inside take481.sh): estimates of the 11 recipes of PREREG.md's fresh test at the student (store B); then CPU: aggregation.  Restartable per layer.
cd /hero/q27/w481; exec 8>logs/fresh.lock; flock -n 8 || exit 7; [ -e aggBfresh.npz ] && exit 7
python3 -W ignore code/s481.py store/B spec/fresh.json s/Bfresh --budget 1200
