#!/usr/bin/env python3
"""free481.py OUT.json (VM, CPU): calib documents no 2B / 27B study since w380 has a ledger line for (all worktrees' ledgers), pools fit / search / qad only (never verify); input of slice481.py."""
import collections, glob, json, re, sys
L = {}
R = "/workspace/radiance-ktq-research/corpora/pools"
for p in [f"{R}/ledger.jsonl"] + glob.glob("/workspace/forks/radiance-ktq-research-w4*/corpora/pools/ledger.jsonl") + glob.glob("/workspace/forks/radiance-ktq-research-w4*/data/**/ledger*.jsonl", recursive=True):
    for l in open(p):
        if l.strip(): r = json.loads(l); L.setdefault(r["use"], set()).add(r["doc"])
used, held = set(), set()                         # held = used for anything but Hessian / row statistics
STAT = ("w409-swj-rows", "w473-cap")               # statistics of other models only: allowed for the few tool-call documents
for u, d in L.items():
    if re.match(r"w(3[89]|4)\d", u):
        used |= d
        if u not in STAT: held |= d
pool = json.load(open(f"{R}/pools-v3.json"))["pool"]
free = [i for i, p in enumerate(pool) if p in ("fit", "search", "qad") and i not in used]
stat = [i for i, p in enumerate(pool) if p in ("fit", "search", "qad") and i in used and i not in held]
json.dump({"free": free, "stat_only": stat, "excluded_uses": sorted(u for u in L if re.match(r"w(3[89]|4)\d", u))}, open(sys.argv[1], "w"))
print(len(stat), "stat only;", len(free), collections.Counter(pool[i] for i in free))
