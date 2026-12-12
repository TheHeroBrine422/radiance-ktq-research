#!/usr/bin/env python3
"""ana3b.py BASE ARM CONTROL LABEL [--json OUT] (w353 item 3; VM) -- f16-vs-control on the SAME positions: KL(base||arm) - KL(base||control) per position, over the positions aligned in both comparisons
(the common prefix before the first divergence of either arm), document-bootstrap 90 % CI. The control is f32 with prefill chunk 64 (rounding-level numerics perturbation); a difference ~0 means the f16 state adds no
decode-time KL beyond a perturbation of that kind. Reports the per-position mean difference and, if given --scale, as a share of the file's LC-A KL to bf16."""
import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); import ana3 as A
a = sys.argv[1:]; base, arm, ctl, lab = a[:4]; sc = float(a[a.index("--scale") + 1]) if "--scale" in a else None; rng = np.random.default_rng(353); res = {"label": lab}
for mode in ("greedy", "sample"):
    B, X, C = A.load(base, mode), A.load(arm, mode), A.load(ctl, mode); docs = []
    for i in sorted(set(B) & set(X) & set(C)):
        b, x, c = B[i], X[i], C[i]; n = min(len(b["ids"]), len(x["ids"]), len(c["ids"])); d = n
        for t in range(n):
            if not (b["ids"][t] == x["ids"][t] == c["ids"][t]): d = t; break
        last = min(d, n - 1); ts = [t for t in range(last + 1) if b["top"][t] and x["top"][t] and c["top"][t]]
        kx = [A.pos_kl(b["top"][t], x["top"][t]) for t in ts]; kc = [A.pos_kl(b["top"][t], c["top"][t]) for t in ts]
        docs.append((len(ts), sum(kx), sum(kc)))
    n = np.array([d[0] for d in docs], float); sx = np.array([d[1] for d in docs]); sc_ = np.array([d[2] for d in docs]); idx = rng.integers(0, len(docs), (4000, len(docs)))
    f = lambda s, nn: s.sum() / max(nn.sum(), 1)
    diff = (sx.sum() - sc_.sum()) / n.sum(); r = (sx[idx].sum(1) - sc_[idx].sum(1)) / np.maximum(n[idx].sum(1), 1)
    o = {"docs": len(docs), "common_positions": int(n.sum()), "kl_arm": float(sx.sum() / n.sum()), "kl_control": float(sc_.sum() / n.sum()), "diff": float(diff), "diff_ci90": [float(np.percentile(r, 5)), float(np.percentile(r, 95))]}
    if sc: o["diff_over_scale"] = o["diff"] / sc; o["diff_ci90_over_scale"] = [o["diff_ci90"][0] / sc, o["diff_ci90"][1] / sc]
    res[mode] = o
    print(f"{lab} {mode}: common positions {o['common_positions']}; KL(f32||f16) {o['kl_arm']:.3e} vs KL(f32||ctl) {o['kl_control']:.3e}; diff {o['diff']:+.2e} [{o['diff_ci90'][0]:+.2e}, {o['diff_ci90'][1]:+.2e}]"
          + (f" = {100 * o['diff_over_scale']:+.2f} % [{100 * o['diff_ci90_over_scale'][0]:+.2f}, {100 * o['diff_ci90_over_scale'][1]:+.2f}] of the LC-A KL to bf16" if sc else ""))
if "--json" in a: json.dump(res, open(a[a.index("--json") + 1], "w"), indent=1)
