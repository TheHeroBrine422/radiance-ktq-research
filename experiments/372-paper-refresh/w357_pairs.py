#!/usr/bin/env python3
"""Read-only paired reads of the w357 (INDEX #345) 2M-row arms, reusing ana357.py's own pair() (HL ratio, 90 % doc bootstrap, tail guard).
Run on box2: python3 -I w357_pairs.py   (writes nothing under /data/q27/w357; prints a JSON to stdout)."""
import json, os, sys
sys.path.insert(0, "/data/q27/w357/code/experiments/357-joint-ftr")
import ana357 as a
W = "/data/q27/w357"
arms = [x for x in ("HEAL", "JHH", "JHH-s1001", "JML", "JML-s1001", "JLH-s1001") if os.path.isdir(f"{W}/reads/{x}")]
out = {"vs_shipped": {}, "vs_HEAL": {}}
for x in arms:
    out["vs_shipped"][x] = a.pair(a.SHIP, f"{W}/reads/{x}")
    if x != "HEAL": out["vs_HEAL"][x] = a.pair(f"{W}/reads/HEAL", f"{W}/reads/{x}")
for k, v in out.items():
    print("==", k)
    for x, p in v.items():
        print(x)
        for s, r in p.items():
            print("   ", s, a.fmt(r), "| better/worse", r and (r["better"], r["worse"]), "| abs", r and (round(r["kl_a"], 5), round(r["kl_b"], 5)))
