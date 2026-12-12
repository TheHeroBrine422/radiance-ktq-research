#!/bin/bash
# qedit354.sh FILE (w354, box2) -- replace every W354-* line of w323's queue.txt by FILE's lines, put at the top (under queue.edit.lock, backup queue.txt.bak354)
set -eu
Q=/data/q27/w323/queue.txt; L=/data/q27/w323/queue.edit.lock
exec 9>$L; flock 9; cp $Q $Q.bak354
{ cat "$1"; awk -F'\t' '$1 !~ /^W354-/' $Q.bak354; } > $Q.part354 && mv $Q.part354 $Q
grep -c '^W354-' $Q
