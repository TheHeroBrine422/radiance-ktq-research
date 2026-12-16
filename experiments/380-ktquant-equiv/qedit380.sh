#!/bin/bash
# qedit380.sh FILE (box2, w380) -- replace every W380-* line of w323's queue.txt by FILE's lines, appended at the END, under queue.edit.lock (backup queue.txt.bak-w380-<time>)
set -eu
Q=/data/q27/w323/queue.txt; L=/data/q27/w323/queue.edit.lock
exec 9>$L; flock 9; cp $Q $Q.bak-w380-$(date +%H%M%S)
{ awk -F'\t' '$1 !~ /^W380-/' $Q; cat "$1"; } > $Q.part380 && mv $Q.part380 $Q
grep -c '^W380-' $Q
