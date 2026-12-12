#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkmon357.py (w357, box2 CPU, once) -- the train-side chat monitor of w357 = w351's 50 chatmon docs minus every calib doc any w357 plan trains (plan-heal-s1000 /
-s1001: 10 of the 50 are training items there) -> /data/q27/w357/mon/chatmon357.json; also asserts that w344's 64 fixed-eval monitor docs are in no plan."""
import json, os
W = "/data/q27/w357"; P = [f"{W}/plan/plans/plan-heal-s{s}.json" for s in (1000, 1001)]
cm = [int(i) for i in json.load(open("/data/q27/w351/mon/chatmon.json"))]; fe = {int(i) for i in json.load(open(f"{W}/plan/ids/monitor344.json"))}
tr = set()
for p in P: tr |= {int(i) for nm, i, n, nr in json.load(open(p))["items"] if nm == "calib"}
assert not (fe & tr), f"fixed-eval docs trained: {sorted(fe & tr)}"
keep = [i for i in cm if i not in tr]
os.makedirs(f"{W}/mon", exist_ok=True); json.dump(keep, open(f"{W}/mon/chatmon357.json.part", "w")); os.replace(f"{W}/mon/chatmon357.json.part", f"{W}/mon/chatmon357.json")
print(f"chatmon357: {len(keep)} of {len(cm)} docs (dropped {len(cm) - len(keep)} trained by a w357 plan); fixed-eval 64 docs: none trained; overlap chatmon / fixed eval {len(set(keep) & fe)}")
