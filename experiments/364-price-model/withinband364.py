#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""withinband364.py Y.json FIT.json -- GLS of the gradient calibration b from the within-band mixes alone (W01-W06, H4, H5: band sums ~ 0, so band effects cancel):
y = c0 + b * (Delta . g) + e, e ~ N(0, Omega_sub + sx^2 I + tau^2 D D^T) at the full:g2 fit's median sx, tau; also b for g1 and the same fit without the gradient (c0 only), likelihood ratio."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit364 import Design
dz = Design(); Y = json.load(open(sys.argv[1])); F = json.load(open(sys.argv[2])); J = Y["_joint"]["f2cxA"]; ids = J["ids"]; pos = {m: i for i, m in enumerate(ids)}
wb = [m for m in ids if dz.kind[m] not in ("band", "heldout-band")]; r = dz.rows(wb); y = np.array([J["y"][pos[m]] for m in wb]); Om = np.array([[J["cov"][pos[a]][pos[b]] for b in wb] for a in wb])
hp = F["models"]["full:g2"]["hyper_median"]; D = dz.Delta[r]
# unit residual u: only the within-band part (g-prior mean b*g excluded) -> tau^2 D D^T
S = Om + hp["sx"] ** 2 * np.eye(len(wb)) + hp["tau"] ** 2 * D @ D.T; Si = np.linalg.inv(S); one = np.ones(len(wb))
print("mixes", wb, "band sums max |sum Delta over band|/0.5:", float(np.abs((D @ dz.B) / 0.5).max()))
def gls(X):
    V = np.linalg.inv(X.T @ Si @ X); c = V @ X.T @ Si @ y; res = y - X @ c; return c, np.sqrt(np.diag(V)), float(res @ Si @ res)
c0, s0, q0 = gls(one[:, None])
for gname in ("g2", "g1"):
    x = D @ dz.g[gname]; c, se, q = gls(np.c_[one, x]); print(gname, f"b = {c[1]:.3f} ± {se[1]:.3f} (z {c[1]/se[1]:.2f}); chi2 gain over c0-only {q0 - q:.2f} (1 dof)")
x2 = np.c_[one, D @ dz.g["g2"], D @ dz.g["g1"]]; c, se, q = gls(x2); print("both", c[1:].round(3), se[1:].round(3), "chi2 gain", round(q0 - q, 2))
