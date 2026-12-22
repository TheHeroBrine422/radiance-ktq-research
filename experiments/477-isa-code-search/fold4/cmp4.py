#!/usr/bin/env python3
"""cmp4.py (colo) -- bits of every finished arm against FITQ's own hash at the same window and search (b0 = exact) and against mad L16 (#254's reference, same tiles), 95 % tile bootstrap"""
import glob, json, numpy as np
W = "/data/work/lead-fold/res"; R = "/data/work/w260/res/ref"; rng = np.random.default_rng(0)
def d(a, b):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]; i = rng.integers(0, n, (4000, n)); f = lambda x, y: np.log(y.mean(-1) / x.mean(-1)) / np.log(4); s = f(a[i], b[i])
    return f"{f(a, b):+.4f} [{np.quantile(s, .025):+.4f}, {np.quantile(s, .975):+.4f}]"
for k in (6, 8, 10, 12):
    mad = glob.glob(f"{R}/mad-K{k // 4}-n1.npy") if k % 4 == 0 else []
    for f in sorted(glob.glob(f"{W}/k{k}-hv*-b*.npy")):
        x = np.load(f); j = json.load(open(f[:-3] + "json")); base = glob.glob(f"{W}/k{k}-hv0-L{j['L']}-b{j['beam']}.npy"); m = np.load(mad[0]).ravel() if mad else None
        if m is not None and m.mean() > 1: m = m / 256
        print(j["tag"], f"Keff {j['Keff']:.4f}", "| vs FITQ", d(x, np.load(base[0])) if base else "-", "| vs mad L16", d(x, m) if m is not None else "-", "| values per byte over histories", j["values_over_histories"], "EDGE" if j["edge"] else "")
