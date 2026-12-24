#!/bin/bash
# dial2b.sh (box2, inside take481.sh with QUEUE=card): finite-difference check (2 documents), then the pass.  exit 0 = done, 3 = again
cd /hero/q27/w481; exec 8>dial/lock; flock -n 8 || exit 7; [ -e dial/dial.npz ] && exit 7
[ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 32 ] || exit 3
if [ ! -e dial/check.ok ]; then python3 -W ignore code/dial2b.py dial/x.npz --docs dial/text.jsonl --limit 40 --check > dial/check.txt 2>&1 || exit 1; cat dial/check.txt
  python3 - <<P || exit 1
import re, sys
t = open("dial/check.txt").read(); r = float(re.search(r"2 KL = ([0-9.]+)", t)[1]); q = re.search(r"all tensors together: sum s ([-+0-9.]+), finite difference ([-+0-9.]+)", t); f = float(q[1]) / float(q[2]); print("check: sum rule", r, "sum s / finite difference", round(f, 3)); sys.exit(not .8 < f < 1.25)
P
  touch dial/check.ok; fi
# 12-23: the first 8,192-token document failed three times, on two cards, with 13 GB free and the same numbers each time. Suspect (memtest481.py tests it): expandable segments keep one open file per 20 MB, and the soft limit here is 1,024 files (~18 GB).
D=dial/text.jsonl,dial/tools.jsonl,dial/agentic.jsonl
[ -e dial/memtest.txt ] || { for n in 1024 4096 65536; do ( ulimit -Sn $n; timeout 60 python3 -W ignore code/memtest481.py ); done; ( unset PYTORCH_ALLOC_CONF; timeout 60 python3 -W ignore code/memtest481.py ); } > dial/memtest.txt 2>&1; cat dial/memtest.txt
ulimit -Sn 65536
if [ ! -e dial/conf ]; then                                  # the longest document first; the first setting that gets through it is used for the rest
  for c in files plain offload; do OFF=; [ $c = files ] || unset PYTORCH_ALLOC_CONF; [ $c = offload ] && OFF=--offload
    if timeout 240 python3 -W ignore code/dial2b.py dial/x.npz --docs dial/agentic.jsonl --probe $OFF > dial/probe-$c.txt 2>&1; then grep PROBE dial/probe-$c.txt; echo $c > dial/conf; break; else echo "probe $c failed: $(grep -E 'Error' dial/probe-$c.txt | tail -n 1 | cut -c1-300)"; fi
  done; [ -e dial/conf ] || exit 1
fi
c=$(cat dial/conf); OFF=; [ $c = files ] || unset PYTORCH_ALLOC_CONF; [ $c = offload ] && OFF=--offload; echo "setting $c"
python3 -W ignore code/dial2b.py dial/dial.npz --docs $D --budget $(( 1300 - SECONDS )) $OFF
rc=$?; [ $rc = 0 ] || exit $rc
nice python3 code/map481.py dial/dial.npz dial/price.json dial; rc=$?; echo "$(date -u +%FT%TZ) dial marks rc=$rc maps $(sha256sum dial/maps.json | cut -c1-16)" | tee -a dial/marks.log
if [ $rc = 0 ]; then for c in 3 0; do setsid nohup bash code/laneD.sh $c code/readj481.sh reads > /dev/null 2>&1 < /dev/null 8>&- 9>&- & done; fi
[ $rc = 0 ] || [ $rc = 4 ]
