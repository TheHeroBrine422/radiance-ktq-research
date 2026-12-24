#!/bin/bash
# check27.sh (box2, inside take481.sh with QUEUE=card).  exit 0 done, 3 again, 7 somebody else has it
cd /hero/q27/w481; mkdir -p c27; exec 8>c27/lock; flock -n 8 || exit 7; [ -e c27/check.md ] && exit 7; ulimit -Sn 65536; [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 32 ] || exit 3
[ -e c27/check.npz ] || { python3 -W ignore code/check27.py c27/check.npz; rc=$?; [ $rc = 0 ] || exit $rc; }
nice python3 code/read27c.py c27/check.npz w27/P1/klrow.npy w27/P1/rows.json w27/agg/P1.npz c27/check.tmp && mv c27/check.tmp c27/check.md && rm -rf c27/check.npz.ck
