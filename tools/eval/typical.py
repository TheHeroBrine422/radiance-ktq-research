#!/usr/bin/env python3
"""typical.py: the statistic that decides KL comparisons (user rule 12-04, restated 12-23): the TYPICAL DOCUMENT.
HL = Hodges-Lehmann estimate (median of all pairwise means) of the per-document log KL ratio, 95 % document bootstrap; several encodes / draws of an arm:
mean of the log ratios per document first.  Next to it: the pooled ratio (sum of KL; what the board shows) and the tail guard (documents above 1.5x / 2x, excess
mass = sum max(0, a - 1.5 b) / sum b; > 0.5 % fires; for map-against-map and MoE comparisons read the guard by its excess mass only, against a same-codes control).
EXCESS KL (user rule 12-23), for MoEs and whenever the reference read against itself is not ~0: only the KL above the noise floor counts.  Floor F = the bf16 model
read again under another harmless setting (prefill chunk size, another build), same documents.  "-5 %" means KL_new = F + 0.95 (KL_old - F).
  excess(A, B, F): typical = the ratio rho at which the HL of ((a - f) - rho (b - f)) / b over documents is 0 (works where a document reads below its floor), pooled =
  (sum a - sum f) / (sum b - sum f).  Caveats: one floor is one draw of the noise, give two when they exist; it assumes noise and damage add up.
TOP-1 in percentage points against the floor: top1(ta, tf, n) with per-document counts of rows whose top-1 token agrees with the reference (column 3 of a `.rows` file).
TAILS (user rule 12-23): 99th and 99.9th percentile of the per-token KL, next to the other arm's and the floor's.
  tails(ka, kb, doc, qs)   ka, kb: per-token KL of the scored rows, doc: their document -> values and ratios with 95 % document intervals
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


def excess(A, B, F, boots=200, seed=0):
    a, b, f = [np.mean([np.asarray(x, float) for x in X], 0) for X in (A, B, F)]; ok = b > 0; a, b, f = a[ok], b[ok], f[ok]; u, v = (a - f) / b, (b - f) / b; n = len(u)

    def rho(i):
        lo, hi = -1.0, 4.0
        for _ in range(16):
            m = (lo + hi) / 2; lo, hi = (m, hi) if hl(u[i] - m * v[i]) > 0 else (lo, m)
        return (lo + hi) / 2
    g = np.random.default_rng(seed); I = [g.integers(0, n, n) for _ in range(boots)]; q = [rho(i) for i in I]; P = lambda i: (a[i].sum() - f[i].sum()) / (b[i].sum() - f[i].sum()); w = [P(i) for i in I]; p = lambda x: 100 * (x - 1); al = np.arange(n)
    return dict(n=n, typical=p(rho(al)), lo=p(np.quantile(q, .025)), hi=p(np.quantile(q, .975)), pooled=p(P(al)), plo=p(np.quantile(w, .025)), phi=p(np.quantile(w, .975)), floor_share=100 * f.sum() / b.sum())


def top1(ta, tf, n, boots=1000, seed=0):
    """agreement of an arm minus the floor's, percentage points [95 % documents]; ta, tf = agreeing rows a document, n = rows a document"""
    ta, tf, n = [np.asarray(x, float) for x in (ta, tf, n)]; d = lambda i: 100 * (ta[i].sum() - tf[i].sum()) / n[i].sum(); g = np.random.default_rng(seed); q = [d(g.integers(0, len(n), len(n))) for _ in range(boots)]
    return dict(pp=d(np.arange(len(n))), lo=np.quantile(q, .025), hi=np.quantile(q, .975), arm=100 * ta.sum() / n.sum(), floor=100 * tf.sum() / n.sum())


def tails(ka, kb, doc, qs=(.99, .999), boots=200, seed=0):
    ka, kb = np.asarray(ka, float), np.asarray(kb, float); u, doc = np.unique(doc, return_inverse=True); g = np.random.default_rng(seed); oa, ob = np.argsort(ka), np.argsort(kb); sa, sb = ka[oa], kb[ob]; da, db = doc[oa], doc[ob]

    def qq(w, srt, d):
        c = np.cumsum(w[d]); return srt[np.minimum(np.searchsorted(c, np.array(qs) * c[-1]), len(srt) - 1)]
    one = np.ones(len(u)); a, b = qq(one, sa, da), qq(one, sb, db); q = []
    for _ in range(boots): w = np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)).astype(float); q.append(qq(w, sa, da) / qq(w, sb, db))
    lo, hi = np.quantile(q, [.025, .975], 0); return [dict(q=x, a=a[i], b=b[i], ratio=100 * (a[i] / b[i] - 1), lo=100 * (lo[i] - 1), hi=100 * (hi[i] - 1)) for i, x in enumerate(qs)]


def line(A, B, **k):
    s = stat(A, B, **k); return f"typical {s['hl']:+.1f} % [{s['lo']:+.1f}, {s['hi']:+.1f}] | pooled {s['pooled']:+.1f} % | better {s['better']}/{s['n']} | tail >1.5x {s['over15']}, >2x {s['over2']}, excess {s['excess']:.2f} %"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; R = [[{d["id"]: d for d in json.load(open(f))["docs"]} for f in a.split(",")] for a in args]; ids = sorted(set.intersection(*[set(x) for r in R for x in r]))
    G = {"all": ids}
    if "--by-source" in sys.argv:
        for i in ids: G.setdefault(R[0][0][i].get("source", "?"), []).append(i)
    for g, ii in G.items():
        if len(ii) > 2: print(f"{g:28s}", line(*[[np.array([x[i]["kl_sum"] for i in ii]) for x in r] for r in R]))
