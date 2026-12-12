#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""plan349.py (w349, CPU, box2: metadata only) -- the data plan of a run349 arm without training: the legacy mix (+ --add docs) at --cap with qad220's
fixed-eval hold-out, data181.plan(V = N, Q) on the --seed order, then qad349.rotate_plan (K windows / step, host cap --park-host-gb). Prints, to the row budget:
optimizer steps, positions / step, distinct documents / step (and documents with >= 256 rows), the deepest carried state, the reserved host bytes (peak) and the
guard's waits / forced steps. --V 1 --K 1 = P12's plan (no rotation)."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "qad", "qad181"))
import data181 as D                # noqa: E402
src = open(os.path.join(HERE, "qad349.py")).read(); ns = {}
exec("import json, os\n" + src[src.index("GIB = 2 ** 30"):src.index("class Trainer(")], ns)
ap = argparse.ArgumentParser(); ap.add_argument("--cap", type=int, default=262144); ap.add_argument("--V", type=int, default=8); ap.add_argument("--Q", type=int, default=12288)
ap.add_argument("--K", type=int, default=1); ap.add_argument("--seed", type=int, default=1000); ap.add_argument("--rows", type=float, default=2e6); ap.add_argument("--add", default="")
ap.add_argument("--park-host-gb", type=float, default=40.0); ap.add_argument("--fe-seed", type=int, default=2181); ap.add_argument("--fixed-eval", type=int, default=20000)
ap.add_argument("--len", type=int, default=2048); ap.add_argument("--model", default="/data/q27/models/qwen38-27b-bf16"); ap.add_argument("--json", default=None)
a = ap.parse_args()
IN = "/data/q27/w214"; chunks = open(f"{IN}/chunks214.txt").read().split()
C = D.Corpus(chunks, a.cap, calib="/data/q27/challenge/golden/calib", pools=f"{IN}/pools214.json", pool="train214", genmask=f"{IN}/genmask")
gc = len(C.g) - 1
if a.add:
    for i in json.load(open(a.add)):
        n = min(a.cap, C.g[gc].ntok(i)); nr = C.g[gc].nrows(i, a.cap)
        if nr >= 16: C.items.append((gc, i, n, nr))
pl = json.load(open(f"{IN}/pools214.json"))["pool"]; cands = [i for i, p in enumerate(pl) if p == "train214"]
rng = np.random.default_rng(a.fe_seed); rng.shuffle(cands); tot = 0; fe = []
for i in cands:
    nr = len(C.g[gc].scored(i, 0, min(a.len, C.g[gc].ntok(i)))[0])
    if nr >= 200: fe.append(i); tot += nr
    if tot >= a.fixed_eval: break
C.items = [x for x in C.items if not (x[0] == gc and x[1] in set(fe))]
order = np.random.default_rng(a.seed).permutation(len(C.items)); base = D.plan(C.items, order, a.V, a.Q)
kv, gdn = ns["state_bytes_model"](a.model)
steps, summ, res = ns["rotate_plan"](base, C.items, a.K, a.park_host_gb * 2**30, kv, gdn) if (a.K < a.V or a.V > 1) else (base, {}, [0] * len(base))
rows = 0; per = []
for k, st in enumerate(steps):
    docs = {}; posn = 0; deep = 0
    for segs in st:
        for (it, s, e) in segs:
            g, i, n, nr = C.items[it]; r = len(C.g[g].scored(i, s, e)[0]); rows += r; posn += e - s; deep = max(deep, e)
            docs[it] = docs.get(it, 0) + r
    per.append({"pos": posn, "docs": len(docs), "docs256": sum(1 for v in docs.values() if v >= 256), "deep": deep, "res_gib": res[k] / 2**30})
    if rows >= a.rows: break
out = {"V": a.V, "Q": a.Q, "K": a.K, "seed": a.seed, "add": a.add or None, "items": len(C.items), "steps_to_budget": len(per), "rows": rows,
       "pos_per_step_median": float(np.median([p["pos"] for p in per])), "docs_per_step_mean": float(np.mean([p["docs"] for p in per])),
       "docs256_per_step_mean": float(np.mean([p["docs256"] for p in per])), "docs256_per_step_min": int(min(p["docs256"] for p in per)),
       "deepest_position": int(max(p["deep"] for p in per)), "peak_reserved_gib_to_budget": float(max(p["res_gib"] for p in per)),
       "steps_with_one_doc256_or_less": int(sum(1 for p in per if p["docs256"] <= 1)), "rotate": {k: v for k, v in summ.items() if k != "windows_per_step"}}
print(json.dumps(out))
if a.json: json.dump({**out, "per_step": per}, open(a.json, "w"))
