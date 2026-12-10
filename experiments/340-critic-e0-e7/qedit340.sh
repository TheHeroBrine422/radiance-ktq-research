#!/bin/bash
# qedit340.sh after ANCHOR_TAG FILE | comment TAG.. | del TAG.. (runs on box2) -- edit w323's queue.txt under `flock /data/q27/w323/queue.edit.lock` (temp file + mv):
#   after: insert FILE's lines (TAG<TAB>command) right after the line whose tag is ANCHOR_TAG, dropping any existing line with one of FILE's tags first (re-insert = move);
#   comment: prefix the named tags' lines with "#w340 " (lead brief: the device-mode N-sp4 / N-sp8 joint lines; kept, not deleted); del: remove the named tags' lines.
set -euo pipefail
Q=/data/q27/w323/queue.txt; op=$1; shift
exec 9>/data/q27/w323/queue.edit.lock; flock 9
tmp=$Q.w340.$$
if [ "$op" = after ]; then
  anchor=$1; f=$2; grep -q "^$anchor"$'\t' "$Q" || { echo "anchor $anchor not found"; exit 2; }
  awk -F'\t' -v A="$anchor" -v F="$f" 'BEGIN{while((getline l < F)>0){n++; L[n]=l; split(l,p,"\t"); T[p[1]]=1}} ($1 in T){next} {print} $1==A{for(i=1;i<=n;i++)print L[i]}' "$Q" > "$tmp"
elif [ "$op" = comment ]; then
  tags=" $* "; awk -F'\t' -v T="$tags" 'index(T, " " $1 " ") && $0 !~ /^#/ {print "#w340 " $0; next} {print}' "$Q" > "$tmp"
elif [ "$op" = del ]; then
  tags=" $* "; awk -F'\t' -v T="$tags" '!index(T, " " $1 " ")' "$Q" > "$tmp"
else echo "op: after | comment | del"; exit 2; fi
mv "$tmp" "$Q"; wc -l "$Q"
