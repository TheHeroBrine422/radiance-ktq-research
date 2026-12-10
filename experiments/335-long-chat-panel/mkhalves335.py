#!/usr/bin/env python3
"""mkhalves335.py CORPUS.meta.jsonl LC.halves.json OUTDIR (box2) -- w335: halves/lcA.json, lcB.json = document indices (golden order) of the halves A / B of the long-chat panel."""
import json, sys, os
meta = [json.loads(l) for l in open(sys.argv[1])]; h = json.load(open(sys.argv[2])); idx = {m["xg_id"]: i for i, m in enumerate(meta)}
assert len(idx) == len(meta) == len(h["A"]) + len(h["B"]), (len(idx), len(meta), len(h["A"]), len(h["B"]))
for half in "AB":
    ii = sorted(idx[x] for x in h[half]); json.dump(ii, open(f"{sys.argv[3]}/lc{half}.json", "w")); print(half, len(ii))
