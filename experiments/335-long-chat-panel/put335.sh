#!/bin/bash
# put335.sh LINES_FILE (box2): put the lines at the TOP of w323's queue.txt (after nothing else), under the queue edit lock; lines whose tag is already in queue.txt are replaced (tag = first field), others of the queue untouched.
Q=/data/q27/w323/queue.txt
flock /data/q27/w323/queue.edit.lock python3 -I - "$1" "$Q" <<'PY'
import sys, os
new = [l for l in open(sys.argv[1]).read().split("\n") if l.strip()]; tags = {l.split("\t")[0] for l in new}
old = [l for l in open(sys.argv[2]).read().split("\n") if l.strip() and l.split("\t")[0] not in tags]
# W335-LC-GOLD stays first; the new lines follow it
first = [l for l in old if l.startswith("W335-LC-GOLD\t")]; rest = [l for l in old if not l.startswith("W335-LC-GOLD\t")]
open(sys.argv[2] + ".w335", "w").write("\n".join(first + new + rest) + "\n"); os.replace(sys.argv[2] + ".w335", sys.argv[2]); print("queue lines:", len(first + new + rest), "of which new:", len(new))
PY
