#!/bin/bash
# qedit343.sh top FILE | del TAG  (w343) -- edit w323's queue.txt on box2 under flock /data/q27/w323/queue.edit.lock (FILE = lines to put at the top, read from stdin on box2)
set -eu
Q=/data/q27/w323/queue.txt; L=/data/q27/w323/queue.edit.lock
case $1 in
top) exec 9>$L; flock 9; cp $Q $Q.bak343; { cat "$2"; cat $Q.bak343; } > $Q.part343 && mv $Q.part343 $Q;;
del) exec 9>$L; flock 9; cp $Q $Q.bak343; awk -F'\t' -v t="$2" '$1 != t' $Q.bak343 > $Q.part343 && mv $Q.part343 $Q;;
*) echo "usage"; exit 2;;
esac
