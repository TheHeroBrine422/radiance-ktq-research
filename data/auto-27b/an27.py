#!/usr/bin/env python3
"""an27.py READS SLICES: AUTO's coarse stage on the 27B by PREREG.md's rules (reads/*.npz, slices/<S>.json = the slice's kld.json)"""
import json, sys
import numpy as np
sys.path.insert(0, "/workspace/radiance-ktq-research/tools/eval"); import typical as ty
R, S = sys.argv[1:3]
for s, arms in (("JUDGE", [("auto", "r13g05"), ("auto", "root"), ("r13g05", "root")]), ("TOOLS", [("auto", "r13g05")])):
    m = json.load(open(f"{S}/{s}.json"))["docs"]; N = len(m); cat = np.array([x["category"] for x in m]); Z = {}
    for a in {x for p in arms for x in p}: z = np.load(f"{R}/{a}.{s}.npz"); Z[a] = {k: z[k] for k in z}
    for a, b in arms:
        A, B, d = Z[a], Z[b], Z[a]["doc"]; assert (d == B["doc"]).all(); n = np.bincount(d, minlength=N); K = [np.bincount(d, x["kl"], N) for x in (A, B)]; T = [np.bincount(d, x["top1"], N) for x in (A, B)]
        for c in (["all"] if s == "JUDGE" else []) + sorted(set(cat)):
            k = (cat == c) | (c == "all"); k &= n > 0; w = k[d]; q = ty.stat([K[0][k]], [K[1][k]]); t = ty.top1(T[0][k], T[1][k], n[k])
            print(f"{s} {a}/{b} {c:12s} n={k.sum():3d} rows={n[k].sum()} typical {q['hl']:+.2f} [{q['lo']:+.2f},{q['hi']:+.2f}] pooled {q['pooled']:+.2f} better {100 * (K[0][k] < K[1][k]).mean():.0f}% top1 {t['arm']:.2f} {t['pp']:+.3f} [{t['lo']:+.3f},{t['hi']:+.3f}]", {x: round(float(v), 2) for x, v in q.items() if x not in ("hl", "lo", "hi", "pooled", "n") and np.isscalar(v)}, flush=True)
            if c == "all" or s == "TOOLS": print("    ", " | ".join(f"p{100 * x['q']:g} {x['a']:.3f} vs {x['b']:.3f} {x['ratio']:+.1f} [{x['lo']:+.1f},{x['hi']:+.1f}]" for x in ty.tails(A["kl"][w], B["kl"][w], d[w], boots=100)), flush=True)
        if s == "TOOLS":
            rng = np.random.default_rng(0); r = {c: np.log(K[0][cat == c] / K[1][cat == c]) for c in sorted(set(cat))}; f = lambda g: np.mean([ty.hl(g(x)) for x in r.values()]); b_ = [f(lambda x: x[rng.integers(0, len(x), len(x))]) for _ in range(1000)]; print("TOOLS equal weight ratio", np.exp([f(lambda x: x), *np.quantile(b_, [.025, .975])]).round(4))
