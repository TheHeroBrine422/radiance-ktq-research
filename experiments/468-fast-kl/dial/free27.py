#!/usr/bin/env python3
"""free27.py DIR SHIP-2.50.json CURVE27.json (VM, no card): what the stored 27B gradients (main27, at uniform K 2.5; one sum per LAYER, not per matrix; 142 text documents) already say about w480's known reads.
Layer damage split inside a layer by weight count, moved by the measured rate curve; against the 29 real mix reads of w480's round 1 (65 other documents), depth shares of DW's fit and the released V1 map.  Post hoc, exploratory."""
import json, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr
P, ship, cv = sys.argv[1:4]; J = lambda p: json.load(open(p)); W = f"{P}/w480"; un = J(f"{W}/run27/st25/round0/sensitivity.json")["layers"]; N = [u["name"] for u in un]; L = np.array([u["layer_index"] for u in un]); w = np.array([u["candidates"][1]["size_bytes"] for u in un], float); w /= w.sum()
D = np.concatenate([np.load(f"{P}/lay-{p}.npz")["D"] for p in ("P1", "P2", "P3")], 1); c = J(cv)["curve"]; r = np.vectorize(lambda k: c[f"{k:g}"]); dm = J(f"{W}/data27/damage-round1.json"); dw = np.array([dm["map"][n] for n in N]); dw /= dw.sum()
def dial(x): x = x / x.sum(); s = np.array([w[L == i].sum() for i in range(64)]); return x[L] * w / s[L]
ds = J(f"{W}/run27/st25/round0/design.json")["mixes"]; R = {m: J(f"{W}/run27/st25/round0/reads/{m}.json")["docs"] for m in list(ds) + ["C"]}; kl = {m: np.array([d["kl_sum"] for d in v]) for m, v in R.items()}; M = [m for m in ds if m in R]; y = np.array([np.log(kl[m].sum() / kl["C"].sum()) for m in M]); K = np.array([ds[m]["K"] for m in M], float); f = lambda d, k: np.log(r(k) @ d)
p = {"weights only": f(w, K), "gradient by layer": f(dial(D.sum(1)), K), "gradient by depth quarter": f(dial(np.repeat(D.sum(1).reshape(4, 16).sum(1) / 16, 16)), K), "DW's own fit (in sample)": dm["g"] * f(dw, K)}
print(f"{len(M)} mixes, real log ratio to uniform: sd {y.std():.3f}"); rng = np.random.default_rng(0)
for n, q in p.items(): print(f"{n:28s} rank correlation {spearmanr(q, y)[0]:.2f}  linear {pearsonr(q, y)[0]:.2f}  RMSE {np.sqrt(np.mean((q - y) ** 2)):.3f}  after removing the mean {(q - y).std():.3f}")
o = []
for _ in range(400): b = rng.integers(0, D.shape[1], D.shape[1]); i = rng.integers(0, len(kl["C"]), len(kl["C"])); yb = np.array([np.log(kl[m][i].sum() / kl["C"][i].sum()) for m in M]); o.append((spearmanr(f(dial(D[:, b].sum(1)), K), yb)[0], spearmanr(f(w, K), yb)[0]))
o = np.array(o); print("documents resampled: gradient by layer", np.percentile(o[:, 0], [2.5, 97.5]).round(2), " minus weights only", np.percentile(o[:, 0] - o[:, 1], [2.5, 97.5]).round(2))
