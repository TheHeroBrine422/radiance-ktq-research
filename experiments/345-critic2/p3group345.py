#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""p3group345.py OUT.json (w345 X0.2, box2 CPU) -- w309's P3 at group level (critic MISSED M2): the per-tensor K2.0 probe dKL (m_dkl; j217 probes.tsv = half A, the jc228
slice probes-jc228slice.tsv = half B) and the A2 swap price (w309's gprice-*-k2 minus -k25, as probes_vs_a2.py) summed per family x 8-layer block. Reports the group
split-half Spearman (A vs B), probe (A+B mean) vs A2 Spearman, each with a 90 % bootstrap CI over groups, and the tensor-level numbers as a check against w309.
Critic's rule: group split-half rho >= 0.8 AND probe-vs-A2 rho >= 0.6 -> allocation re-search as a group-priced knapsack inside +-0.25 K; otherwise close per-tensor re-search."""
import glob, json, os, sys
import numpy as np
R = "/data/q27/w309/results"


def tsv(p):
    rows = [l.rstrip("\n").split("\t") for l in open(p)]; return {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}


A, B = tsv(f"{R}/probes.tsv"), tsv(f"{R}/probes-jc228slice.tsv")
price = {}
for f in sorted(glob.glob(f"{R}/gprice-G-*-k2.json")):
    k2 = json.load(open(f)); k25 = json.load(open(f.replace("-k2.json", "-k25.json")))
    for k in k2: price[k] = k2[k]["price"] - k25[k]["price"]
keys = [k for k in A if k in B and k in price and A[k]["m_dkl"] != "" and B[k]["m_dkl"] != ""]


def rank(v): o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v)); return r


def spear(u, v): return float(np.corrcoef(rank(u), rank(v))[0, 1])


def boot(u, v, n=2000):
    rng = np.random.default_rng(0); ix = rng.integers(0, len(u), (n, len(u))); b = np.array([spear(u[i], v[i]) for i in ix]); return [float(np.percentile(b, 5)), float(np.percentile(b, 95))]


out = {}
a = np.array([float(A[k]["m_dkl"]) for k in keys]); b = np.array([float(B[k]["m_dkl"]) for k in keys]); p = np.array([price[k] for k in keys])
out["tensor"] = {"n": len(keys), "split_half": spear(a, b), "split_half_ci": boot(a, b), "probeA_vs_a2": spear(a, p), "probeAB_vs_a2": spear(a + b, p), "probeAB_vs_a2_ci": boot(a + b, p)}
for block in (8, 16):
    G = {}
    for k, x, y, z in zip(keys, a, b, p):
        g = (A[k]["family"], int(A[k]["layer"]) // block); G.setdefault(g, [0.0, 0.0, 0.0, 0]); G[g][0] += x; G[g][1] += y; G[g][2] += z; G[g][3] += 1
    gs = sorted(G); ga = np.array([G[g][0] for g in gs]); gb = np.array([G[g][1] for g in gs]); gp = np.array([G[g][2] for g in gs])
    out[f"group_family_x_{block}layers"] = {"groups": len(gs), "split_half": spear(ga, gb), "split_half_ci": boot(ga, gb), "probeAB_vs_a2": spear(ga + gb, gp), "probeAB_vs_a2_ci": boot(ga + gb, gp),
                                            "pass_rule": bool(spear(ga, gb) >= 0.8 and spear(ga + gb, gp) >= 0.6)}
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
