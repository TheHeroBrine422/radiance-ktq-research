#!/usr/bin/env python3
"""#353: how much of the V3 (#183) search's accepted gain was real? Split-half reliability and winner's curse on w358's moves358.npz
(per move: logr on even / odd documents of the same slice vs the move's ref). Usage: wc353.py moves358.npz"""
import sys, numpy as np
M = np.load(sys.argv[1], allow_pickle=False)
A, B, L, dec, size, rnd = M["logrA"], M["logrB"], M["logr"], M["decision"], M["size"], M["round"]
ok = np.isfinite(A) & np.isfinite(B)
rng = np.random.default_rng(353)
print("moves", ok.sum(), "| decisions:", {d: int((dec[ok] == d).sum()) for d in np.unique(dec[ok])})
def boot(f, idx, n=2000):
    v = [f(rng.choice(idx, len(idx))) for _ in range(n)]; return np.percentile(v, [5, 95])
def rel(idx):
    r = np.corrcoef(A[idx], B[idx])[0, 1]; return r
for name, m in [("all", ok), ("2.0–2.75", ok & (size <= 2.75)), ("3.0–3.25", ok & (size >= 3.0))]:
    idx = np.where(m)[0]
    r = rel(idx); rf = 2 * r / (1 + r)
    lo, hi = boot(rel, idx)
    print(f"\n[{name}] n {len(idx)}: half-half corr {r:.3f} [{lo:.3f}, {hi:.3f}] -> full-slice reliability (Spearman-Brown) {rf:.3f}")
    print(f"  sd half A {A[idx].std():.4f}  B {B[idx].std():.4f}  sd(A-B)/2 (half noise) {np.std(A[idx]-B[idx])/2:.4f}")
    # winner's curse: select on half A as the search would (improving), read half B
    for thr in (0.0, -0.005, -0.01):
        s = idx[A[idx] < thr]
        if len(s) < 10: continue
        f = lambda j: B[j].mean() / A[j].mean()
        sh = f(s); lo2, hi2 = boot(f, s)
        s2 = idx[B[idx] < thr]; f2 = lambda j: A[j].mean() / B[j].mean(); sh2 = f2(s2)
        print(f"  select half A logr < {thr:+.3f}: n {len(s)}, mean A {A[s].mean():+.4f} -> B {B[s].mean():+.4f}: kept {sh:.2f} [{lo2:.2f}, {hi2:.2f}] | reverse (B->A) kept {sh2:.2f}; B<0 in {np.mean(B[s]<0):.0%}")
    acc = idx[np.isin(dec[idx], ["accept", "accepted", "adopt", "keep"])]
    if len(acc):
        print(f"  accepted moves n {len(acc)}: full logr mean {L[acc].mean():+.4f}; halves A {A[acc].mean():+.4f} B {B[acc].mean():+.4f}; "
              f"both halves < 0 in {np.mean((A[acc]<0)&(B[acc]<0)):.0%}; shrink estimate (x reliability {rf:.2f}) -> true ≈ {rf*L[acc].mean():+.4f}")
