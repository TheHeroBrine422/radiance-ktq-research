#!/usr/bin/env python3
"""est482.py AGG_A.npz AGG_A482.npz OUT.md (VM): the frozen prediction rule for w482's 2B encodes.  Reference = mean estimate of the 12 encodes of the null cluster (p0120 / p0122 / p0102 / p0013, seeds 1-3; real KL 0.0 +- 0.2 %).
F-coh (a) = primary, F-diag (a) = second, both in %, gradient-document bootstrap; one encode's own luck is about 2.3 / 1.2 % (sd over seeds) and is not in the interval."""
import sys
import numpy as np
A, N = (dict(np.load(p)) for p in sys.argv[1:3]); d = np.nonzero(A["part"] == "G")[0]; nm = A["names"].tolist(); rng = np.random.default_rng(482); ix = rng.integers(0, len(d), (2000, len(d))); out = open(sys.argv[3], "w")
ref = {f: np.mean([A[f][nm.index(f"{c}-s{j}")][d] for c in ("p0120", "p0122", "p0102", "p0013") for j in (1, 2, 3)], 0) for f in ("coh", "diag")}
print("| encode | F-coh (a), primary | F-diag (a), second |\n|---|---|---|", file=out)
for i, n in enumerate(N["names"].tolist()): v = {f: N[f][i][d] for f in ref}; print(f"| {n} |" + "".join(f" {100 * (v[f].sum() / r.sum() - 1):+.2f} ± {(100 * v[f][ix].sum(1) / r[ix].sum(1)).std():.2f} |" for f, r in ref.items()), file=out)
