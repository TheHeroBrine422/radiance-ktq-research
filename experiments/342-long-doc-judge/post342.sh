#!/bin/bash
# post342.sh (box2) -- w342: after the LD golden is recorded: A-half index list (ldA.json only), verify (counts / mask / finiteness / spot check), dedup audit. CPU only (niced). Restartable.
set -e
PY=/data/q27/venv/bin/python; C=/data/q27/w342/code/experiments/342-long-doc-judge; L=/data/q27/w342/logs
cd /data/q27/w342
$PY -I $C/halfidx342.py > $L/halfidx.log 2>&1
[ -f /data/q27/pools342/ld/verify.json ] || nice -n 10 $PY -I $C/verify342.py ld --chat 6 > $L/verify-ld.log 2>&1
[ -f /data/q27/pools342/dedupcheck.json ] || nice -n 10 $PY -I $C/dedupcheck342.py ld > $L/dedupcheck.log 2>&1
touch /data/q27/w342/POST.done
