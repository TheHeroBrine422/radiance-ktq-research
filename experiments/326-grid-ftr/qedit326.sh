#!/bin/bash
# qedit326.sh top|del TAG [LINE] -- edit w323's queue.txt on box2 under `flock /data/q27/w323/queue.edit.lock` (temp file + mv; lead 12-10: w326 / w327 both
# insert jobs at the top), touching only the named line: `top TAG LINE` puts LINE (TAG<TAB>command, read from stdin when LINE is -) first, replacing an existing line
# of that TAG; `del TAG` removes that TAG's line. Runs on box2 (copy there or call through ssh).
set -euo pipefail
Q=/data/q27/w323/queue.txt; op=$1; tag=$2
line=${3:-}; [ "$line" = "-" ] && line=$(cat)
exec 9>/data/q27/w323/queue.edit.lock; flock 9
tmp=$Q.w326.$$
if [ "$op" = top ]; then
  [ "${line%%$'\t'*}" = "$tag" ] || { echo "LINE must start with TAG<TAB>"; exit 2; }
  { printf '%s\n' "$line"; awk -F'\t' -v t="$tag" '$1 != t' "$Q"; } > "$tmp"
elif [ "$op" = del ]; then
  awk -F'\t' -v t="$tag" '$1 != t' "$Q" > "$tmp"
else echo "op: top | del"; exit 2; fi
mv "$tmp" "$Q"; head -3 "$Q" | cut -c1-160
