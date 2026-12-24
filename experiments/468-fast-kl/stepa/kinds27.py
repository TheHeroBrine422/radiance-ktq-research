#!/usr/bin/env python3
"""kinds27.py A27DIR W480 (CPU, exploratory, after the marks) -- size and unit kinds of the prices' misses on w480's mixes: predicted (additive) against real change of the typical document; offset; and per band the factor on its price that fits best with a free offset (one band at a time, 24 tries: look only at what shows at both points)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/radiance-ktq-research/tools/eval")
from typical import hl  # noqa: E402
A, W = sys.argv[1:3]; J = lambda p: json.load(open(p)); st = J(f"{W}/run27/st25/state.json")["units"]; c = J(f"{W}/code27/curve27.json")["curve"]; r = np.vectorize(lambda k: c[f"{k:g}"]); band = np.array([u["band"] for u in st]); rng = np.random.default_rng(498); F = {}
for tag, ds, pat, mp in (("uniform", f"{W}/run27/st25/round0/design.json", f"{W}/run27/st25/round0/reads/{{}}.json", "mapU"), ("DW", f"{W}/data27/design-dw2.json", f"{W}/run27lad/probe/25b-{{}}.json", "mapDW")):
    z = np.load(f"{A}/{'U' if tag == 'uniform' else tag}.npz", allow_pickle=True); ix = {k: i for i, k in enumerate(z["keys"].tolist())}; V = np.stack([z["K"][[ix[k] for k in u["keys"]]].sum(0) for u in st]) / 2; m0 = J(f"{W}/data27/{mp}.json"); K0 = np.array([m0[u["name"]] for u in st]); D = J(ds)["mixes"]; M = [m for m in D if os.path.exists(pat.format(m))]; R = lambda m: np.array([d["kl_sum"] for d in J(pat.format(m))["docs"]]); C = R("C"); LR = np.array([np.log(R(m) / C) for m in M])
    X = np.array([r(np.array(D[m]["K"], float)) / r(K0) - 1 for m in M]); s = V.sum(1) / V.sum(); T = X * s; add = T.sum(1); y = np.expm1([hl(x) for x in LR]); off = (y - add).mean(); n = len(C); b = [np.mean(np.expm1([hl(x[i]) for x in LR]) - X @ (V[:, i].sum(1) / V[:, i].sum())) for i in rng.integers(0, n, (200, n))]; q = np.percentile(b, [2.5, 97.5])
    print(f"\n{tag}: {len(M)} mixes; mean change predicted {100 * add.mean():+.1f} %, real {100 * y.mean():+.1f} %: offset {100 * off:+.1f} points [{100 * q[0]:+.1f}, {100 * q[1]:+.1f}] (documents); spread predicted {100 * add.std():.1f}, real {100 * y.std():.1f}; slope {np.polyfit(add, y, 1)[0]:.2f}; mixes better than the center {int((y < 0).sum())}; residual sd with slope 1 {100 * (y - add).std():.2f}")
    for g in sorted(set(band)):
        t = T[:, band == g].sum(1); e = y - add; f = np.polyfit(t, e, 1); res = e - np.polyval(f, t); F.setdefault(g, []).append((1 + f[0], f[0] / (res.std() * np.sqrt(len(M) / (len(M) - 2)) / (t.std() * np.sqrt(len(M)))), 100 * s[band == g].sum()))
print("\n| band | share of the damage, at uniform / DW % | best factor on its price (z of the difference from 1), uniform | DW |\n|---|---|---|---|")
for g, v in F.items(): print(f"| {g} | {v[0][2]:.1f} / {v[1][2]:.1f} | {v[0][0]:.2f} ({v[0][1]:+.1f}) | {v[1][0]:.2f} ({v[1][1]:+.1f}) |")
