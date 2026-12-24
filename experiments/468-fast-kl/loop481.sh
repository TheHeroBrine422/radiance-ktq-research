#!/bin/bash
# loop481.sh SCRIPT (box2, detached): take a card (take481.sh rules) for SCRIPT until it exits 0; three failures in a row stop it.  Between two holds the card is left alone for 60 s.
W=/hero/q27/w481; cd $W; n=0
while [ ! -e STOP ]; do bash code/take481.sh 1500 bash $1 >> logs/$(basename $1 .sh).log 2>&1; rc=$?; case $rc in 0) for p in A B; do nice python3 code/agg481.py store/$p s/$p agg$p.npz >> logs/agg.log 2>&1; done; echo "$(date -u +%FT%TZ) RESUME-W481 $1 ALL DONE" >> logs/take.log; exit;; 3) n=0;; 9) exit;; *) n=$((n+1)); [ $n -ge 3 ] && { echo "$(date -u +%FT%TZ) RESUME-W481 $1 GAVE UP rc=$rc" >> logs/take.log; exit 1; };; esac; sleep 60; done
