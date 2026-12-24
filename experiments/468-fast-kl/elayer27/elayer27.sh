#!/bin/bash
# elayer27.sh (box2, inside take481.sh with QUEUE=card): stops by itself at 0.8 card-h (2,880 s) of its own time.  exit 0 done, 3 again, 7 somebody else has it
cd /hero/q27/w481; mkdir -p el; exec 8>el/lock; flock -n 8 || exit 7; [ -e el/DONE ] && exit 7; ulimit -Sn 65536; [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 32 ] && [ $(df --output=avail -BG /hero | tail -n 1 | tr -dc 0-9) -ge 160 ] || exit 3
u=$(cat el/card.sec 2>/dev/null || echo 0); T=$SECONDS; left=$(( 2880 - u )); [ $left -gt 60 ] || { echo "card budget used ($u s)"; exit 1; }
BUDGET=$(( left < 1250 ? left : 1250 )) python3 -W ignore code/elayer27.py el/docs.jsonl el/out; rc=$?; echo $(( u + SECONDS - T )) > el/card.sec; [ $rc = 0 ] && touch el/DONE; exit $rc
