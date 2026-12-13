#!/usr/bin/env python3
"""smoke_table.py DIR -- the smoke_w359.sh results: best K_eff a (code, K, L) (scale parabola) and dK vs mad L16 on the same tiles."""
import sys, os, glob, json, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from search355 import best_keff, valu_of, lds_of
d = sys.argv[1]; res = {}
for f in glob.glob(os.path.join(d, "*_K*_L*.jsonl")):
    n = os.path.basename(f)[:-6]; name, K, L = n.rsplit("_", 2)
    for r in map(json.loads, open(f)):
        if "res" in r: res[(name, float(K[1:]), int(L[1:]))] = (best_keff(r), r["code"], r["us_per_weight"])
fits = {}
for f in glob.glob(os.path.join(d, "lut*_K*.lut.jsonl")):
    rows = [json.loads(l) for l in open(f)]; fits[os.path.basename(f).split(".")[0]] = rows[-1]["keff"]
Ks = sorted(set(k for _, k, _ in res)); names = sorted(set((n, L) for n, _, L in res), key=lambda x: (x[1], x[0]))
print("| code | L | VALU / weight | LDS / weight | " + " | ".join(f"K{K:g} K_eff (dK vs mad L16)" for K in Ks) + " |")
print("|---|---|---|---|" + "---|" * len(Ks))
for n, L in names:
    cells = []
    for K in Ks:
        r = res.get((n, K, L)); m = res.get(("mad", K, 16))
        if not r: cells.append("–"); continue
        k = r[0][0]; e = " edge" if r[0][2] else ""
        cells.append(f"{k:.4f} ({k - m[0][0]:+.4f}){e}" if m else f"{k:.4f}")
    code = next(v[1] for kk, v in res.items() if kk[0] == n and kk[2] == L)
    print(f"| {n} | {L} | {valu_of(code):.2f} | {lds_of(code):.2f} | " + " | ".join(cells) + " |")
if fits: print("\nLloyd fits, in-sample K_eff on the 2,048 fit tiles (last round): " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(fits.items())))
