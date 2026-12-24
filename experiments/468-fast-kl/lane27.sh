#!/bin/bash
# lane27.sh CARD SCRIPT (box2, detached): waits in line on one card, holds <= 25 min, back in line until SCRIPT says 0.  Three failures in a row stop it.  Marker in logs/take.log: RESUME-W481 <script>
W=/hero/q27/w481; cd $W; export QUEUE=$1; n=0; L=logs/$(basename $2 .sh).log
while [ ! -e STOP ]; do bash code/take481.sh 1500 bash $2 >> $L 2>&1; rc=$?
  case $rc in 0) echo "$(date -u +%FT%TZ) RESUME-W481 $(basename $2) ALL DONE" >> logs/take.log; exit;; 3|124) n=0;; 7) exit;; *) n=$((n+1)); [ $n -ge 3 ] && { echo "$(date -u +%FT%TZ) RESUME-W481 $(basename $2) GAVE UP rc=$rc" >> logs/take.log; exit 1; };; esac; sleep 5
done
