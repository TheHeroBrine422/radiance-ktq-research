#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""checkprice327.py DATA_DIR VARIANT LOG.jsonl (w327, #313) -- the knapsack's fitted f2s prices vs the f2s the quantizer measured on the variant's encode
(quantmix327's job log at the picked K): relative error per key, split into interpolated (K in [2, 3]) and extrapolated keys, and by side (K < 2, K > 3).
Out: DATA_DIR/<VARIANT>-pricecheck.json."""
import json, math, os, statistics as st, sys
from collections import defaultdict
D, V, LOG = sys.argv[1:4]
P = defaultdict(dict)
for K in (2.0, 2.5, 3.0):
    for l in open(f"{D}/in/w309-K{K:g}-log.jsonl"): r = json.loads(l); P[r["key"]][K] = r["proxy_err_2s"]
lg = {k: {K: math.log2(v[K]) for K in v} for k, v in P.items()}
kfam = lambda k: ".".join(k.split(".")[-2:])
slo = defaultdict(list); shi = defaultdict(list)
for k, v in lg.items(): slo[kfam(k)].append((v[2.5] - v[2.0]) / 0.5); shi[kfam(k)].append((v[3.0] - v[2.5]) / 0.5)
SLO = {f: st.median(x) for f, x in slo.items()}; SHI = {f: st.median(x) for f, x in shi.items()}


def lf(k, K):                                    # = knap327.lf
    v = lg[k]
    if K < 2.0: return v[2.0] + SLO[kfam(k)] * (K - 2.0)
    if K > 3.0: return v[3.0] + SHI[kfam(k)] * (K - 3.0)
    lo, hi = (2.0, 2.5) if K <= 2.5 else (2.5, 3.0)
    return v[lo] + (v[hi] - v[lo]) * (K - lo) / 0.5


G = defaultdict(list); rows = []
for l in open(LOG):
    r = json.loads(l); k, K, m = r["key"], float(r["K"]), r.get("proxy_err_2s")
    if m is None: continue
    e = 2 ** lf(k, K) / m - 1                    # predicted / measured - 1
    side = "lt2" if K < 2 else "gt3" if K > 3 else "in"
    G[side].append(e); G["all"].append(e); rows.append({"key": k, "K": K, "measured": m, "predicted": 2 ** lf(k, K), "rel_err": e})
def summ(x):
    a = sorted(abs(v) for v in x)
    return {"n": len(x), "mean": st.mean(x), "median_abs": a[len(a) // 2], "p90_abs": a[int(0.9 * len(a))], "max_abs": a[-1]} if x else None
out = {"variant": V, "groups": {g: summ(x) for g, x in G.items()}, "keys": rows}
json.dump(out, open(f"{D}/{V}-pricecheck.json", "w"), indent=1)
for g, s in out["groups"].items(): print(g, s)
