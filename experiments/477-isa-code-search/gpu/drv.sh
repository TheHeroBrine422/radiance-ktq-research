#!/bin/bash
# drv.sh CARD: works through steps.txt (lines "name<TAB>command"), one lock hold a step (<= 580 s), resumable. Two drivers may run side by side. Card seconds are added to used.txt.
cd /data/w490/gx; mkdir -p st out; export HIP_VISIBLE_DEVICES=$1; echo $$ > drv$1.pid
while true; do n=$(while IFS=$'\t' read -r a c; do [ -n "$a" ] && [ ! -e st/$a.done ] && [ ! -e st/$a.fail ] && [ ! -e st/$a.claim ] && { echo "$a"; break; }; done < steps.txt); [ -z "$n" ] && break
exec 9>>/data/q27/locks/card$1.lock; flock 9
n=$(while IFS=$'\t' read -r a c; do [ -n "$a" ] && [ ! -e st/$a.done ] && [ ! -e st/$a.fail ] && mkdir st/$a.claim 2>/dev/null && { echo "$a"; break; }; done < steps.txt); [ -z "$n" ] && { exec 9>&-; break; }
c=$(awk -F'\t' -v n="$n" '$1==n{print $2}' steps.txt); t=$(date +%s); timeout -k 10 580 bash -c "$c" > st/$n.log 2>&1 9>&-; r=$?; echo "$n card$1 $(( $(date +%s) - t )) s rc $r $(date +%H:%M)" >> used.txt; exec 9>&-
rmdir st/$n.claim; if [ $r = 0 ]; then touch st/$n.done; elif [ $r = 124 ]; then echo "$n timed out, goes back in line" >> used.txt; else touch st/$n.fail; fi; sleep 2; done; echo "DRV DONE card$1" >> used.txt
