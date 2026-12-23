#!/bin/bash
# own491.sh ARM (box2, a labq step: card held, CARD set): the t4 level of ARM rebuilt, one per-position read of own-tools + 40 turns of own-agent-fit1, trunk deleted.  Skipped when read.
set -e
T=/hero/q27/w506; Q=/data/q27; PY=$Q/venv/bin/python; arm=$1; cd $T
[ -s reads-own/$arm/pos.npz ] && exit 0
trap 'rm -rf $T/arms-own/$arm' EXIT
ROCR_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 $PY /hero/q27/w460/t4/box2/arms_build308.py $Q/w308/levels $T/arms-own $arm
$PY read491.py $arm own
