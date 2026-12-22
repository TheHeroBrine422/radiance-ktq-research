#!/bin/bash
# watch485.sh (box2) -- one status log for run485.sh + q1b.sh: /hero/q27/w485/status.log.  Ends with "W485 ALL DONE" or a line "W485 FAILED <what>" (failures are written as soon as seen)
cd /hero/q27/w485; S=status.log; echo "start $(date -u +%T)" > $S; seen=""
alive() { ps -eo args | grep -qE "^(/bin/)?bash $1"; }
bad() { [[ "$seen" == *"|$1|"* ]] || { seen="$seen|$1|"; echo "W485 FAILED $1 $(date -u +%T)" >> $S; }; }
while :; do
  a=0; alive run485.sh && a=1; b=0; alive q1b.sh && b=1
  while read -r l; do bad "$l"; done < <(grep -hE "rc [1-9]|failed" res/holds.txt 2>/dev/null; grep -lE "FAILED|rc -|rows missing|error" t/q1/[123]-*.txt 2>/dev/null)
  if [ $a = 0 ] && [ $b = 0 ]; then
    grep -q ALLDONE res/holds.txt 2>/dev/null || bad "run485.sh ended early"; grep -q ALLDONE t/q1/holds.txt 2>/dev/null || bad "q1b.sh ended early"
    for x in A I S base main; do [ -f res/kl-$x.json ] || bad "no KL read $x"; done
    [ -z "$seen" ] && echo "W485 ALL DONE $(date -u +%T)" >> $S || echo "W485 FAILED (finished with failures) $(date -u +%T)" >> $S; exit; fi
  sleep 20
done
