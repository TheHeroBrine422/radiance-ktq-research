#!/usr/bin/env python3
"""rrank.py FILE K [N]: isearch ring / gx output -> bits over mad L16 (one-tile rings, same tiles) and over mad at the same window and ring (se over rings), best first; references always shown."""
import sys, math
f, K, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 15; R = {}; REF = ("mad16", "mad", "n8", "pkb", "gf2")
for l in open(f):
    c = l.rstrip("\n").split("\t")
    if len(c) < 9 or float(c[3]) != K: continue
    r = int(c[4]); d = [float(x) for x in c[8].split()]; q = 8 // r if r < 8 else 1; R[(c[0], c[1])] = ([sum(d[i * q:i * q + q]) / q for i in range(len(d) // q)], c[7])
n = min(len(v[0]) for v in R.values()); m = lambda d: sum(d[:n]) / n
def g(d, b): a, e = m(d), m(b); v = sum((d[i] / a - b[i] / e) ** 2 for i in range(n)); return f"{-.5 * math.log2(a / e):+.4f} ({.5 * math.sqrt(v) / n / math.log(2):.4f})"
B = {k[0]: v[0] for k, v in R.items() if k[0] in ("mad16", "mad")}; print(f"K {K:g}: {len(R)} codes, {n * 8} tiles; over mad L16 (se) | over mad same window (se)"); i = 0
for k, v in sorted(R.items(), key=lambda x: m(x[1][0])):
    ref = k[0].split()[0].split("x")[0].split("r")[0] in REF or k[0].startswith("gf2") or k[0] in REF
    if i < N or k[0] in REF: print(f"  {g(v[0], B['mad16'])} | {g(v[0], B['mad'])} s {v[1]} {k[0]}\t{k[1]}")
    i += 1
