#!/usr/bin/env python3
"""iidsmoke.py DIR -- paired i.i.d. K_eff of the smoke codes (DIR/codes.txt, outputs c<i>_K<K>) vs code 1 (mad) on the same tiles:
each code at its best grid scale (the grid's best point), dK = -log4(sum D / sum D_mad), 90 % tile bootstrap."""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from search355 import read_jsonl, best_keff
d = sys.argv[1]; codes = [l.strip() for l in open(os.path.join(d, "codes.txt")) if l.strip()]
for K in (2, 3, 4):
    recs = {}
    for i in range(1, len(codes) + 1):
        p = os.path.join(d, f"c{i}_K{K}")
        if not os.path.exists(p + ".jsonl"): continue
        r = read_jsonl(p + ".jsonl")[0]; D = np.fromfile(p + ".D.f64").reshape(len(r["res"]), -1)
        j = int(np.argmax([x["keff"] for x in r["res"]])); recs[i] = (best_keff(r), D[j], r)
    Dm = recs[1][1]
    for i, (b, D, r) in recs.items():
        dk = -math.log(D.sum() / Dm.sum()) / math.log(4)
        rs = np.random.RandomState(0); idx = rs.randint(0, len(D), (2000, len(D))); bs = -np.log(D[idx].sum(1) / Dm[idx].sum(1)) / math.log(4)
        print(f"K{K} | {codes[i - 1]} | K_eff {b[0]:.4f} (scale {b[1]:.3f}{', edge' if b[2] else ''}) | dK {dk:+.4f} [{np.quantile(bs, .05):+.4f}, {np.quantile(bs, .95):+.4f}] | {r['us_per_weight']:.1f} us/w")
