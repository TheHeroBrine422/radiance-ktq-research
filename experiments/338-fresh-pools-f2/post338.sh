#!/bin/bash
# post338.sh (box2) -- w338: after both goldens are recorded: A-half index lists, verify (counts / mask / finiteness / spot check), dedup audit. CPU only (niced). Restartable.
set -e
PY=/data/q27/venv/bin/python; C=/data/q27/w338/code/experiments/338-fresh-pools-f2; L=/data/q27/w338/logs
cd /data/q27/w338
$PY -I $C/halfidx338.py > $L/halfidx.log 2>&1
for p in cx xc; do [ -f /data/q27/pools338/$p/verify.json ] || nice -n 10 $PY -I $C/verify338.py $p --chat 5 > $L/verify-$p.log 2>&1; done
[ -f /data/q27/pools338/dedupcheck.json ] || nice -n 10 $PY -I $C/dedupcheck338.py cx xc > $L/dedupcheck.log 2>&1
touch /data/q27/w338/POST.done
