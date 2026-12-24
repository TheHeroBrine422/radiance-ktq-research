#!/usr/bin/env python3
"""report507.py RUNSDIR OUT.json ARM [ARM ...] (VM, numpy) -- end-of-run held-out KL of each arm against its own step 0, on the FULL curve set
(docs.npz: per-document summed KL at step 0 / last raw / last averaged weights).  Per arm and weights: pooled ratio (sum / sum) with a 95 %
document-bootstrap interval; typical document = Hodges-Lehmann estimate of the per-document log ratios (median of Walsh averages), exp'd, with a
95 % bootstrap interval; documents better; pooled ratio by kind.  Per-token tails and top-1 are not stored by ftr507 (only document sums)."""
import json, sys
import numpy as np
R, OUT, *ARMS = sys.argv[1:]; rng = np.random.default_rng(0); B = 2000
def hl(x):
    i, j = np.triu_indices(len(x)); return float(np.median((x[i] + x[j]) / 2))
o = {}
for a in ARMS:
    z = np.load(f"{R}/{a}/docs.npz"); n = z["rows_per_doc"].astype(np.float64); k = z["kinds"]; s0 = z["step0"]; ok = n > 0; ix = rng.integers(0, ok.sum(), (B, ok.sum())); o[a] = {"kl_step0": float(s0.sum() / n.sum())}
    for w in ("last_raw", "last_avg"):
        s = z[w]; lr = np.log(s[ok] / s0[ok]); p = s[ok].sum() / s0[ok].sum()
        pb = s[ok][ix].sum(1) / s0[ok][ix].sum(1); hb = [hl(lr[r]) for r in ix[:300]]
        o[a][w] = dict(kl=float(s.sum() / n.sum()), pooled=float(p), pooled_ci=np.percentile(pb, [2.5, 97.5]).round(4).tolist(), hl=float(np.exp(hl(lr))),
                       hl_ci=np.exp(np.percentile(hb, [2.5, 97.5])).round(4).tolist(), better=int((lr < 0).sum()), docs=int(ok.sum()),
                       by_kind={str(t): round(float(s[k == t].sum() / s0[k == t].sum()), 4) for t in sorted(set(k.tolist()))})
    r, v = o[a]["last_raw"], o[a]["last_avg"]
    print(f"{a:16s} step0 {o[a]['kl_step0']:.6f} | raw pooled {r['pooled']:.4f} {r['pooled_ci']} HL {r['hl']:.4f} {r['hl_ci']} better {r['better']}/{r['docs']} | avg pooled {v['pooled']:.4f} {v['pooled_ci']} HL {v['hl']:.4f} {v['hl_ci']} better {v['better']}")
json.dump(o, open(OUT, "w"), indent=1)
