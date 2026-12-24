#!/usr/bin/env python3
"""comb481.py ROWS.json (thor / colo, CPU): does a learned combination beat the plain gradient estimate on a HELD-OUT KIND of change?  Every model is fitted on the other kinds only (its settings too, by leaving one training kind out)."""
import json, sys, warnings
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
warnings.filterwarnings("ignore"); R = json.load(open(sys.argv[1])); F = [k for k in R[0] if k not in ("kind", "name", "y")]; X = np.array([[r[f] for f in F] for r in R]); y = np.array([r["y"] for r in R]); kind = np.array([r["kind"] for r in R]); K = list(dict.fromkeys(kind))
MONO = tuple(1 if f.startswith(("D2", "diag", "coh", "win", "E")) and ".t" not in f else 0 for f in F); rm = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))
ridge = lambda a: (lambda: make_pipeline(StandardScaler(), Ridge(alpha=a))); tree = lambda d, n: (lambda: xgb.XGBRegressor(max_depth=d, n_estimators=n, learning_rate=.1, subsample=.8, monotone_constraints=MONO, reg_lambda=3, random_state=0, n_jobs=4))
class Resid:                                              # correction on top of D2doc: the model learns only what D2doc misses
    def __init__(s, m): s.m = m()
    def fit(s, X, y): s.m.fit(X, y - X[:, F.index("D2doc")]); return s
    def predict(s, X): return X[:, F.index("D2doc")] + s.m.predict(X)
fam = {"ridge": [ridge(a) for a in (1, 10, 100, 1000)], "trees": [tree(d, n) for d in (2, 3) for n in (50, 200)], "D2doc + ridge": [(lambda a=a: Resid(ridge(a))) for a in (10, 100, 1000)], "D2doc + trees": [(lambda d=d, n=n: Resid(tree(d, n))) for d in (2, 3) for n in (50, 200)]}
def cv(mk, tr): return np.mean([rm(mk().fit(X[tr & (kind != k)], y[tr & (kind != k)]).predict(X[tr & (kind == k)]), y[tr & (kind == k)]) for k in K if (tr & (kind == k)).any()])
print(f"{len(R)} changes, {len(F)} features\n\n| held-out kind | n | predict 0 | " + " | ".join(["best single (picked on the others)", "E_in + E_out", "D2doc", "D2win", "F-diag (a)", *fam]) + " |\n|---|---|---|" + "---|" * (5 + len(fam))); rng = np.random.default_rng(0)
for h in K:
    te = kind == h; tr = ~te; s = [np.mean([rm(X[tr & (kind == k)][:, i], y[tr & (kind == k)]) for k in K if k != h]) for i in range(len(F))]; b = int(np.argmin(s)); P = {"single": X[te][:, b], "E": .288 * X[te][:, F.index("E_in")] + 1.091 * X[te][:, F.index("E_out")], "D2doc": X[te][:, F.index("D2doc")], "D2win": X[te][:, F.index("D2win")], "diag": X[te][:, F.index("diag.a")]}
    for n, ms in fam.items(): m = min(ms, key=lambda q: cv(q, tr)); P[n] = m().fit(X[tr], y[tr]).predict(X[te])
    big = abs(y[te]) >= 1; print(f"| {h} | {te.sum()} | {rm(0, y[te]):.2f} | " + " | ".join((f"{F[b]}: " if n == "single" else "") + f"{rm(p, y[te]):.2f}, sign {int((np.sign(p[big]) == np.sign(y[te][big])).sum())} / {int(big.sum())}" for n, p in P.items()) + " |")
