#!/bin/bash
# qedit364.sh FILE (box2, w364) -- replace every W364-* line of w323's queue.txt by FILE's lines, appended at the END (behind the other workers' lines), under queue.edit.lock (backup queue.txt.bak-w364-<time>)
set -eu
Q=/data/q27/w323/queue.txt; L=/data/q27/w323/queue.edit.lock
exec 9>$L; flock 9; cp $Q $Q.bak-w364-$(date +%H%M%S)
{ awk -F'\t' '$1 !~ /^W364-/' $Q; cat "$1"; } > $Q.part364 && mv $Q.part364 $Q
grep -c '^W364-' $Q
