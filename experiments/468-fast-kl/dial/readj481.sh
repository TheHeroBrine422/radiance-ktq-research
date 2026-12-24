#!/bin/bash
# readj481.sh (box2, inside take481.sh with QUEUE=card): judge reads, only after map481.py's marks passed
cd /hero/q27/w481; exec 8>dial/lock; flock -n 8 || exit 7; [ -e dial/reads/DT-2.5.json ] && exit 7; [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 32 ] || exit 3
python3 -c "import json,sys; sys.exit(not json.load(open('dial/maps.json'))['pass'])" || exit 1
python3 -W ignore code/readj481.py dial/maps.json dial/reads
