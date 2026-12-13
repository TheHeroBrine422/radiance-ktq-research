#!/usr/bin/env python3
"""summ.py runb.log -- median over 3 rounds of us_med per (rate, shape, M) for build (base) / build-c1 / build-c2, ratio to base"""
import re, sys, collections, statistics as st
d = collections.defaultdict(list); cur = None
for l in open(sys.argv[1]):
    m = re.match(r"## rate (\S+) round (\d+) (\S+)", l)
    if m: cur = (m[1], m[3]); continue
    f = l.split()
    if cur and len(f) > 8 and f[4] == "a8q": d[(cur[0], f[0], int(f[3]), cur[1])].append(float(f[5]))
print(f"{'rate':>6} {'shape':8} {'M':>2} {'base us':>8} {'c1/base':>8} {'c2/base':>8}")
agg = collections.defaultdict(list)
for (r, sh, M, v) in sorted({k for k in d}):
    if v != "build": continue
    b = st.median(d[(r, sh, M, "build")]); c1 = st.median(d[(r, sh, M, "build-c1")]); c2 = st.median(d[(r, sh, M, "build-c2")])
    print(f"{r:>6} {sh:8} {M:>2} {b:8.1f} {c1/b:8.3f} {c2/b:8.3f}")
    agg[M].append((c1 / b, c2 / b))
import math
for M, v in sorted(agg.items()):
    print(f"M={M}: geomean over {len(v)} cells  c1 {math.exp(st.mean(math.log(x[0]) for x in v)):.4f}  c2 {math.exp(st.mean(math.log(x[1]) for x in v)):.4f}")
