#!/bin/bash
# st340.sh -- one line per W340 queue job (done / fail / running / pending) + the scheduler's last lines (box2)
cd /data/q27/w323
grep -o "^W340-[^	]*" queue.txt | while read t; do
  if [ -e queue/$t.done ]; then s="done $(cat queue/$t.done)"; elif [ -e queue/$t.fail ]; then s=FAIL; elif grep -q "start $t " logs/sched.log; then s=RUN; else s=-; fi; echo "$t $s"; done | column -t
tail -n 4 logs/sched.log; date -u +%T
