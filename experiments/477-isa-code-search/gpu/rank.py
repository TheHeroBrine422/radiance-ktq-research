#!/usr/bin/env python3
"""rank.py FILE K [N]: gx output -> gain in bits over mad L16 (one-tile rings, same tiles) and over mad at the same window and ring, 95 % bootstrap over rings of 8 tiles."""
import sys, numpy as np
f, K, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 20; R = {}
for l in open(f):
    n, p, L, k, r, seed, first, sc, D = l.rstrip("\n").split("\t")
    if float(k) == K: R[(int(L), int(r), p)] = (n, np.array(D.split(), float))
def red(d, r): return d if r == 8 else d.reshape(-1, 8 // r).mean(1)
M = {(L, r): red(d, r) for (L, r, p), (n, d) in R.items() if n == "mad"}; g = np.random.default_rng(1); b16 = M.get((16, 1)); rows = []
for (L, r, p), (n, d) in R.items():
    d = red(d, r); ix = g.integers(0, len(d), (1000, len(d))); s = []
    for b in (b16, M.get((L, r))):
        if b is None or len(b) != len(d): s.append("       -               "); continue
        q = -.5 * np.log2(d[ix].mean(1) / b[ix].mean(1)); s.append(f"{-.5*np.log2(d.mean()/b.mean()):+.4f} [{np.quantile(q,.025):+.4f}, {np.quantile(q,.975):+.4f}]")
    rows.append((d.mean(), f"L {L} ring {r}  over mad L16 {s[0]}  same window {s[1]}  {n}\t{p}"))
print(f"K {K:g}: {len(rows)} codes, {len(d) * 8} tiles"); [print(" ", x) for _, x in sorted(rows)[:N]]; [print("  ref", x) for _, x in sorted(rows) if x.split("\t")[0].endswith("  mad") or "pkb" in x.split("\t")[0]]
