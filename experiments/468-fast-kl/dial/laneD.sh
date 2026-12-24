#!/bin/bash
# laneD.sh CARD SCRIPT TAG (box2, detached): like lane27.sh, marker RESUME-W481-DIAL <TAG>
W=/hero/q27/w481; cd $W; export QUEUE=$1; n=0; L=logs/$(basename $2 .sh).log
while [ ! -e STOPDIAL ]; do bash code/take481.sh 1500 bash $2 >> $L 2>&1; rc=$?
  case $rc in 0) echo "$(date -u +%FT%TZ) RESUME-W481-DIAL $3 ALL DONE" >> logs/take.log; exit;; 3|124) n=0;; 7) exit;; *) n=$((n+1)); [ $n -ge 2 ] && { echo "$(date -u +%FT%TZ) RESUME-W481-DIAL $3 GAVE UP rc=$rc" >> logs/take.log; exit 1; };; esac; sleep 5
done
