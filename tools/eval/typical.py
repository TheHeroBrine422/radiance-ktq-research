#!/usr/bin/env python3
"""typical.py: the statistic that decides KL comparisons (user rule 12-04, restated 12-23): the TYPICAL DOCUMENT.
HL = Hodges-Lehmann estimate (median of all pairwise means) of the per-document log KL ratio, 95 % document bootstrap; several encodes / draws of an arm:
mean of the log ratios per document first.  Next to it: the pooled ratio (sum of KL; what the board shows) and the tail guard (documents above 1.5x / 2x, excess
mass = sum max(0, a - 1.5 b) / sum b; > 0.5 % fires; for map-against-map and MoE comparisons read the guard by its excess mass only, against a same-codes control).
  stat(A, B)   A, B: lists (one array of per-document KL sums a draw, same documents in the same order) -> dict;  line(...) -> text
  CLI: typical.py A.json[,A2.json] B.json[,B2.json]   (`ktquant kl` read files: docs[].id / kl_sum / source)   [--by-source]"""
import json, math, sys
import numpy as np


def hl(r):
    i, j = np.triu_indices(len(r)); return float(np.median((r[i] + r[j]) / 2))


def stat(A, B, boots=1000, seed=0):
    A, B = [np.asarray(a, float) for a in A], [np.asarray(b, float) for b in B]; assert len(A) == len(B) and all(len(a) == len(B[0]) for a in A + B)
    ok = np.all([(a > 0) & (b > 0) for a, b in zip(A, B)], 0); A, B = [a[ok] for a in A], [b[ok] for b in B]
    r = np.mean([np.log(a / b) for a, b in zip(A, B)], 0); n = len(r); g = np.random.default_rng(seed); q = [hl(r[g.integers(0, n, n)]) for _ in range(boots if n < 700 else min(boots, 300))]
    a, b = np.sum(A, 0), np.sum(B, 0); p = lambda v: 100 * (math.exp(v) - 1)
    return dict(n=n, hl=p(hl(r)), lo=p(np.quantile(q, .025)), hi=p(np.quantile(q, .975)), pooled=p(np.mean([math.log(x.sum() / y.sum()) for x, y in zip(A, B)])), better=int((r < 0).sum()),
                over15=int((a > 1.5 * b).sum()), over2=int((a > 2 * b).sum()), excess=100 * float(np.maximum(0, a - 1.5 * b).sum() / b.sum()))


def line(A, B, **k):
    s = stat(A, B, **k); return f"typical {s['hl']:+.1f} % [{s['lo']:+.1f}, {s['hi']:+.1f}] | pooled {s['pooled']:+.1f} % | better {s['better']}/{s['n']} | tail >1.5x {s['over15']}, >2x {s['over2']}, excess {s['excess']:.2f} %"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; R = [[{d["id"]: d for d in json.load(open(f))["docs"]} for f in a.split(",")] for a in args]; ids = sorted(set.intersection(*[set(x) for r in R for x in r]))
    G = {"all": ids}
    if "--by-source" in sys.argv:
        for i in ids: G.setdefault(R[0][0][i].get("source", "?"), []).append(i)
    for g, ii in G.items():
        if len(ii) > 2: print(f"{g:28s}", line(*[[np.array([x[i]["kl_sum"] for i in ii]) for x in r] for r in R]))
