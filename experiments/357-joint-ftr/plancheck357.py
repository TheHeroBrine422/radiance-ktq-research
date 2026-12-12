#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""plancheck357.py PLAN.json [--K 3] (w357, box2 CPU) -- the R-rot regrouping of a plan231 plan, as qad357.build_data builds it (data181.plan with the plan's
queues / branch starts at V x Q, then qad349.rotate_plan K), checked for the branch semantics the trainer relies on:
  - every stream's windows stay in plan order (each window = that stream's segments of one plan step);
  - every branch item with start > 0 (a cut = copy of the snapshot, cut_last = the snapshot itself, or a history piece continuing from it) finds its session's
    snapshot (the last history piece, ending exactly at its start) in ITS OWN stream: the trainer's per-stream snapshot is the one it branches from (a miss
    would not be wrong, only slow: qad220 then rebuilds the prefix from the item's own tokens);
  - optimizer steps, windows per step, token counts. Prints a summary; exit 1 on a violation."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "..", "..", "tools", "qad", "qad181"), os.path.join(HERE, "..", "349-interleave")): sys.path.insert(0, p)
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("plan"); ap.add_argument("--K", type=int, default=3); ap.add_argument("--park-gb", type=float, default=40.0)
a = ap.parse_args()
import data181 as D                                      # noqa: E402
from qad349 import rotate_plan                           # noqa: E402  (imports torch / qad347 chain: CPU is fine)

px = json.load(open(a.plan)); V, Qn = int(px["V"]), int(px["Q"])
names = {}; items = []
for nm, i, n, nr in px["items"]: items.append((names.setdefault(nm, len(names)), int(i), int(n), int(nr)))
br = {int(k): (r, int(s), sg, int(sd)) for k, (r, s, sg, sd) in (px.get("branch") or {}).items()}
starts = {k: v[1] for k, v in br.items() if v[1]}
steps = D.plan(items, None, V, Qn, queues=px["queues"], starts=starts)
new, summ, _ = rotate_plan(steps, items, a.K, a.park_gb * 2**30, 0, 0)
bad = 0
for s in range(V):                                       # order per stream
    orig = [st[s] for st in steps if st[s]]; got = [st[s] for st in new if st[s]]
    if orig != got: bad += 1; print(f"stream {s}: window order changed")
snap = {}                                                # session -> (stream, offset) of its snapshot (a history piece ending at a branch point)
for k, st in enumerate(new):
    for s, segs in enumerate(st):
        for (it, sa, sb) in segs:
            b = br.get(it)
            if b is None: continue
            role, start, sg, sd = b; key = (sg, sd)
            if start and sa == start and snap.get(key) != (s, start):     # the item's first segment takes the snapshot (qad220 branch_in)         # a cut (copy / cut_last) or a continuing history piece needs its session's snapshot in ITS stream
                bad += 1; print(f"step {k} stream {s}: branch item {it} ({role}, start {start}) without its snapshot in this stream: {snap.get(key)}")
            if role == "hist" and sb >= items[it][2]: snap[key] = (s, sb)   # qad220 branch_out: a history piece's END is the snapshot
            elif role == "cut_last" and sa == start: snap.pop(key, None)
tok = [sum(b_ - a_ for segs in st for (_, a_, b_) in segs) for st in new]
print(json.dumps({"plan": a.plan, "V": V, "Q": Qn, "K": a.K, "plan_steps": len(steps), "opt_steps": len(new), "branch_items": len(br),
                  "cuts": sum(1 for v in br.values() if v[0] != "hist"), "windows_per_step": summ["windows_per_step"], "tokens_per_step_mean": float(np.mean(tok)),
                  "violations": bad}))
sys.exit(1 if bad else 0)
