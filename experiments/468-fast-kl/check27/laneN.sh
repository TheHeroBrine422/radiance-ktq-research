#!/bin/bash
# laneN.sh CARD SCRIPT TAG (box2, detached): waits in line on one card (holds <= 25 min) until SCRIPT ends.  Always leaves one line in logs/take.log: RESUME-W481-<TAG> <script> ALL DONE | GAVE UP rc=..  (none when another lane of the same job finished it)
W=/hero/q27/w481; cd $W; export QUEUE=$1; b=$(basename $2 .sh); n=0
while :; do bash code/take481.sh 1500 bash $2 >> logs/$b.log 2>&1; rc=$?
  case $rc in 0) echo "$(date -u +%FT%TZ) RESUME-W481-$3 $b ALL DONE" >> logs/take.log; exit;; 7) exit;; 3) n=0;; *) n=$((n+1)); [ $n -ge 2 ] && { echo "$(date -u +%FT%TZ) RESUME-W481-$3 $b GAVE UP rc=$rc" >> logs/take.log; exit 1; };; esac; sleep 5
done
