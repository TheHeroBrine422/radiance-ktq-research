#!/usr/bin/env python3
"""diag481.py AGG_B.npz KLG_DIR SCORED.npy ROWS.json (VM): after the test set was read, descriptive only.  (1) slopes over changes up to |10 %| (PREREG.md's range) for test and development; (2) the estimate against the real KL of the SAME gradient documents,
which separates the estimate's own error from the error of reading other documents."""
import json, sys
import numpy as np
from cmp481 import Agg
from labels481 import boot, read
from scipy.stats import spearmanr
B = Agg(sys.argv[1]); R = json.load(open(sys.argv[4])); off = np.asarray(R["offsets"]); z = B.z
q = {"D2": z["D1"].sum(1) + z["Q_coh"], "D2diag": z["D1"].sum(1) + z["Q_diag"], "D2win": z["D1"].sum(1) + z["Q_win"], "D2doc": z["D1"].sum(1) + z["Q_doc"]}; rng = np.random.default_rng(5)
def line(t, x, y, k):
    x, y = np.array(x)[k], np.array(y)[k]; s = lambda i: (x[i] * y[i]).sum() / (x[i] ** 2).sum(); b = np.percentile([s(rng.integers(0, len(x), len(x))) for _ in range(4000)], [2.5, 97.5])
    print(f"| {t} | {len(x)} | {np.sqrt(((x - y) ** 2).mean()):.2f} | {np.sqrt((y ** 2).mean()):.2f} | {s(np.arange(len(x))):.2f} [{b[0]:.2f}, {b[1]:.2f}] | {spearmanr(x, y)[0]:.2f} |")
print("## Changes up to |10 %|\n\n| set, estimate | n | RMSE % | RMSE of predict 0 | slope [95 %, over changes] | Spearman |\n|---|---|---|---|---|---|")
for t, part, sl, names, ref in (("development", "G", "K", [n for n in B.ix if n.startswith("fz-") or n.endswith("-fz") or n == "root-none"], "root-swj"), ("test L", "G", "L", None, "x464-root"), ("test TL (tools)", "GT", "TL", None, "x464-root")):
    N = names or [n for n in B.ix if n.startswith("x464-") and n != "x464-root" and read(n, sl) is not None]; d = B.sel(part); k0 = read("root-swj" if sl == "K" else "root", sl)[0]; y = np.array([boot(read(n, sl)[0], k0, 200)[0] for n in N if read(n, sl) is not None]); N = [n for n in N if read(n, sl) is not None]
    for f, v in q.items(): r = v[B.ix[ref]][d]; line(f"{t}, {f}", [100 * (v[B.ix[n]][d] - r).sum() / (z["point_kl"][d] + r).sum() for n in N], y, abs(y) <= 10)
print("\n## Same documents: real KL on G against the estimate and against the judge slices\n\n| change | real KL on G % | D2 | D2win | D2doc | judge slices (K+K2+K3 or L) |\n|---|---|---|---|---|---|")
sc = np.load(sys.argv[3]); import os
K = {f[:-4]: np.add.reduceat(np.load(f"{sys.argv[2]}/{f}").astype(np.float64) * sc, off[:-1]) for f in sorted(os.listdir(sys.argv[2]))}; d = B.sel("G"); a, b, c = [], {f: [] for f in q}, []
print(f"KL of the root with swj on G: read {K['root-swj'][d].sum() / z['rows'][d].sum():.4f}, store {z['point_kl'][d].sum() / z['rows'][d].sum():.4f}", file=sys.stderr)
for n in K:
    if n in ("root-swj", "root") or n not in B.ix or not (n.startswith("fz") or n.endswith("fz") or n == "root-none" or n.startswith("x464")): continue
    y = 100 * (K[n][d].sum() / K["root-swj"][d].sum() - 1); p = {f: 100 * v[B.ix[n]][d].sum() / z["point_kl"][d].sum() for f, v in q.items()}; sl = "L" if n.startswith("x464") else "K"; j = boot(read(n, sl)[0], read("root" if sl == "L" else "root-swj", sl)[0], 200)[0]
    print(f"| {n} | {y:+.2f} | {p['D2']:+.2f} | {p['D2win']:+.2f} | {p['D2doc']:+.2f} | {j:+.2f} |"); a.append(y); c.append(j); [b[f].append(p[f]) for f in q]
print("\n| estimate against real KL on G | n | RMSE % | RMSE of predict 0 | slope | Spearman |\n|---|---|---|---|---|---|"); k = np.ones(len(a), bool)
for f in q: line(f, b[f], a, k)
line("real KL on G against the judge slices", a, c, k)
