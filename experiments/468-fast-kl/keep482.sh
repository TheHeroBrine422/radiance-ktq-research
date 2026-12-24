#!/bin/bash
# keep482.sh (box2, detached, no card): w482's `clean` step deletes a 2B encode after its reads.  Hard-link the first assembled level (codes without swj) into w481/keep/<id> so that its estimate can still be made.
# Reads nothing of w482's results.  Stops keeping when /hero has < 215 GB free (the filler stops at 200).  Stop: touch /hero/q27/w481/STOPKEEP
W=/hero/q27/w481; E=/hero/q27/w482/2b/enc; mkdir -p $W/keep
while [ ! -e $W/STOPKEEP ]; do
  for d in $E/*/; do n=$(basename $d); [ -s $d/stamp.json ] && [ -s $d/model.safetensors ] && [ ! -e $W/keep/$n ] || continue
    [ $(df --output=avail -BG /hero | tail -n 1 | tr -dc 0-9) -ge 215 ] || { echo "$(date -u +%FT%TZ) $n NOT kept, disk" >> $W/logs/keep.log; continue; }
    mkdir $W/keep/$n.part && ln $d/model.safetensors $d/model.safetensors.index.json $W/keep/$n.part/ && cp $d/stamp.json $W/keep/$n.part/ && mv $W/keep/$n.part $W/keep/$n && echo "$(date -u +%FT%TZ) kept $n" >> $W/logs/keep.log
  done; sleep 60
done
