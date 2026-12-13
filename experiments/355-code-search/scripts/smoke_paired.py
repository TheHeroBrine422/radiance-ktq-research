#!/usr/bin/env python3
"""smoke_paired.py DIR -- paired dK vs mad with a 90 % tile-bootstrap CI (dK = -log4(mean D_code / mean D_mad)), per arm and K."""
import sys, os, glob, json, numpy as np
d = sys.argv[1]; rng = np.random.RandomState(0)
def D(n, K): f = os.path.join(d, f"{n}_K{K}.D.f64"); return np.fromfile(f) if os.path.exists(f) else None
print("| arm | K2 dK [90 % CI] | K3 | K4 |"); print("|---|---|---|---|")
for n in ("gf2", "v2run1", "v2w2madt", "lut2"):
    cells = []
    for K in (2, 3, 4):
        a, m = D(n, K), D("mad", K)
        if a is None or m is None: cells.append("–"); continue
        pt = -np.log(a.mean() / m.mean()) / np.log(4); idx = rng.randint(0, len(a), (2000, len(a)))
        bs = -np.log(a[idx].mean(1) / m[idx].mean(1)) / np.log(4); lo, hi = np.percentile(bs, [5, 95])
        cells.append(f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"| {n} | " + " | ".join(cells) + " |")
print(f"\nmad K_eff: " + ", ".join(f"K{K} {-np.log(D('mad', K).mean()) / np.log(4):.4f}" for K in (2, 3, 4) if D("mad", K) is not None) + f" ({len(D('mad', 2))} tiles, seed 555 from 5000)")
