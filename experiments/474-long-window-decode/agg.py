#!/usr/bin/env python3
# agg.py FILE.jsonl [...]: time ratio to the first variant: geometric mean over shapes of the median over passes, and the pass-to-pass range of that mean.
import json, math, sys, statistics as st
from collections import defaultdict
d = defaultdict(dict); order = []
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); d[r["path"], r["T"], r["K"], r["shape"]].setdefault(r["v"], []).append(r["us"]); order += [r["v"]] if r["v"] not in order else []
cells = defaultdict(lambda: defaultdict(list)); base = order[0]
for (p, T, K, s), vs in d.items():
    if base not in vs: continue
    for v, t in vs.items():
        b = vs[base]; n = min(len(b), len(t)); cells[p, T, K][v].append((st.median(t) / st.median(b), [t[i] / b[i] for i in range(n)], st.median(t)))
g = lambda x: math.exp(sum(map(math.log, x)) / len(x))
print("| path | T | K | shapes | " + " | ".join(order) + " |\n|" + "---|" * (4 + len(order)))
for k in sorted(cells, key=lambda k: (["gemv", "nt", "i8", "wdec8", "prefill"].index(k[0]), k[1], k[2])):
    c = cells[k]; row = []
    for v in order:
        if v not in c: row.append("-"); continue
        x = c[v]; ps = [g([y[1][i] for y in x]) for i in range(min(len(y[1]) for y in x))]
        row.append(f"{g([y[2] for y in x]):.1f} us" if v == base else f"{g([y[0] for y in x]):.3f} ({min(ps):.3f}-{max(ps):.3f})")
    print(f"| {k[0]} | {k[1]} | {k[2]:g} | {len(c[base])} | " + " | ".join(row) + " |")
