#!/usr/bin/env python3
"""loco346.py STATS.npz OUT.json (w346 item 2a, second part) -- per-category effect of a bucketed per-expert K allocation: for each document category c (13 xcorp categories), the loss of the
allocation chosen (a) on ALL documents (calibration mix = deployment mix; c is part of it) and (b) on all documents EXCEPT category c (leave-one-category-out: the user's domain is missing from the calibration mix),
scored on category c's statistics; gain = 1 - loss(alloc) / loss(uniform). Models: usage, energy (router weight^2 x output energy), B = 3 buckets, K-bar 3 (the gain is K-bar independent in this model)."""
import json, sys
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], "/dev/null"] + sys.argv[3:]
import importlib.util, os
Z = np.load(sys.argv[1], allow_pickle=True); n, Ew = Z["n"], Z["Ew"]; cat = Z["cat"]; D, L, E = n.shape
def wf(w, cnt, Kbar, lo=1.0, hi=6.0):
    w = np.maximum(w, 1e-30); free = np.ones(len(w), bool); K = np.zeros(len(w))
    for _ in range(50):
        c = cnt[free]; tot = Kbar * cnt.sum() - (K[~free] * cnt[~free]).sum(); lg = 0.5 * np.log2(w[free]); mu = (tot - (c * lg).sum()) / c.sum()
        Kf = mu + lg; K[free] = Kf; bad = (Kf < lo) | (Kf > hi)
        if not bad.any(): break
        idx = np.where(free)[0][bad]; K[idx] = np.where(Kf[bad] < lo, lo, hi); free[idx] = False
    return K
def alloc(w, B, Kbar):
    o = np.argsort(-w); cuts = np.linspace(0, len(w), B + 1).astype(int); K = np.zeros(len(w))
    sums = np.array([w[o[cuts[i]:cuts[i + 1]]].sum() for i in range(B)]); cnt = np.diff(cuts).astype(float); Kb = wf(sums / cnt, cnt, Kbar)
    for i in range(B): K[o[cuts[i]:cuts[i + 1]]] = Kb[i]
    return K
loss = lambda w, K: float((np.maximum(w, 0) * 4.0 ** (-K)).sum())
Kbar, B = 3.0, 3; out = {}
for model, W in (("usage", n), ("energy", Ew)):
    for c in sorted(set(cat)):
        m = cat == c; WA_all = W.sum(0); WA_loco = W[~m].sum(0); WC = W[m].sum(0); g_in, g_lo = [], []
        for l in range(L):
            u = np.full(E, Kbar); lu = loss(WC[l], u)
            g_in.append(1 - loss(WC[l], alloc(WA_all[l], B, Kbar)) / lu); g_lo.append(1 - loss(WC[l], alloc(WA_loco[l], B, Kbar)) / lu)
        out.setdefault(model, {})[c] = {"docs": int(m.sum()), "tokens": int(Z["ntok"][m].sum()), "gain_in_mix": float(np.mean(g_in)), "gain_loco": float(np.mean(g_lo))}
json.dump(out, open("data/w346/item2/loco346.json", "w"), indent=1)
for model, d in out.items():
    print(f"### {model} model, B = {B} buckets, per category (alloc on all docs / alloc without the category)\n| category | docs | tokens | gain, in mix | gain, leave-category-out |\n|---|---|---|---|---|")
    for c, x in d.items(): print(f"| {c} | {x['docs']} | {x['tokens']:,} | {100 * x['gain_in_mix']:+.1f} % | {100 * x['gain_loco']:+.1f} % |")
    print(f"| **mean over categories** | | | {100 * np.mean([x['gain_in_mix'] for x in d.values()]):+.1f} % | {100 * np.mean([x['gain_loco'] for x in d.values()]):+.1f} % |\n")
