#!/usr/bin/env python3
"""feat481.py AGG_A AGG_B BASE.json OUT.json (VM): one row per change with known KL (development + test, both already read): features in % and the KL change; `kind` = the whole kind of change that is held out together."""
import json, sys
import numpy as np
from cmp481 import Agg
from labels481 import CAND, ROOTS, errs, read
A, B = Agg(sys.argv[1]), Agg(sys.argv[2]); J = json.load(open(sys.argv[3])); z = B.z; d = B.sel("G"); rows = []
Q = {"D1": z["D1"].sum(1), **{f"D2{k}": z["D1"].sum(1) + z[f"Q_{k}"] for k in ("diag", "coh", "win", "doc")}}; thirds = lambda v, n, r, t: 100 * (v[n][8 * t:8 * t + 8][:, d].sum() - v[r][8 * t:8 * t + 8][:, d].sum()) / v[r][:, d].sum()
def feat(n, ref):
    f = {}; i, r = B.ix[n], B.ix[ref]
    for k, v in Q.items(): f[k] = 100 * (v[i][d] - v[r][d]).sum() / (z["point_kl"][d] + v[r][d]).sum()
    for k in ("diag", "coh", "win"): f[k + ".a"] = A.pred(n, k, ref)[0]
    f["Elayer"] = A.pred(n, "sq", ref)[0]
    for t in range(3): f[f"D1.t{t}"] = 100 * (z["D1"][i][8 * t:8 * t + 8][:, d].sum() - z["D1"][r][8 * t:8 * t + 8][:, d].sum()) / z["point_kl"][d].sum(); f[f"diag.a.t{t}"] = thirds(A.z["layers"], A.ix[n], A.ix[ref], t)
    e = lambda m: np.sum(list(J[m].values()), 0) if m in J else errs(m)
    a, b = e(n), e(ref); f["E_in"], f["E_out"] = 100 * (a[0] / b[0] - 1), 100 * (a[1] / b[1] - 1); return f
def add(kind, name, y, fs): rows.append({"kind": kind, "name": name, "y": float(y), **{k: float(np.mean([f[k] for f in fs])) for k in fs[0]}})
k0 = read("root-swj")[0]; l0 = read("root", "L")[0]; rt = np.mean([read(n)[0] for n in ROOTS if read(n) is not None], 0); r0 = read("root")[0]
for n in B.ix:
    if n.startswith("fz-") or n == "root-none": add("gate doses, swj off (w460)", n, 100 * (read(n)[0].sum() / k0.sum() - 1), [feat(n, "root-swj")])
    elif n.endswith("-fz") and read(n) is not None: add("agents' scale edits (w448)", n, 100 * (read(n)[0].sum() / k0.sum() - 1), [feat(n, "root-swj")])
    elif n.startswith("x464-r") and n not in ("x464-root", "x464-r0005", "x464-r0022") and read(n, "L") is not None: add("recipes (w464)", n, 100 * (read(n, "L")[0].sum() / l0.sum() - 1), [feat(n, "x464-root")])
    elif n.startswith("dial-"): add("dials to K 3", n, 100 * (read(n)[0].sum() / r0.sum() - 1), [feat(n, "root")])
for c in CAND:
    ms = [f"{c}-s{j}" for j in (1, 2, 3)]; s = [read(m)[0] for m in (c, "rand-" + c, *ms) if read(m) is not None]; add("encoder candidates", c, 100 * (np.mean(s, 0).sum() / rt.sum() - 1), [feat(m, "root") for m in ms])
json.dump(rows, open(sys.argv[4], "w"), indent=0); import collections; print(len(rows), collections.Counter(r["kind"] for r in rows))
