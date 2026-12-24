#!/usr/bin/env python3
"""type27.py AGGDIR GDOCS.json CAT.json READS OUT.md (VM; after compare, descriptive): the 27B test by text type and tool-call source, with document bootstrap intervals, and where the misses come from (few documents? second-order term?)."""
import json, sys
import numpy as np
from test27 import BLIND, load, rd
A, G, C, R, om = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3])), sys.argv[4], sys.argv[5]; out = open(om, "w"); w = lambda s="": print(s, file=out); rng = np.random.default_rng(27)
ci = lambda a, b, n=4000: (lambda i: np.percentile(100 * a[i].sum(1) / b[i].sum(1), [2.5, 97.5]))(rng.integers(0, len(a), (n, len(a))))
f = lambda a, b: f"{100 * a.sum() / b.sum():+.1f} [{ci(a, b)[0]:+.1f}, {ci(a, b)[1]:+.1f}]"
for tools in (False, True):
    nm, Q, k, rows, ps, cat = load(A, tools); g = [d for p in ps for d in G[p]]; assert len(g) == len(k) and all(int(r) == d[4] for r, d in zip(rows, g)); typ = np.array([d[2] if tools else d[1] for d in g]); N = ["r0067", "r0064", "r13g05", "r0013", "root-swj-g050", "root-swj-g100"]; sl = ("klF", "klT") if tools else ("klF",)
    r0 = {f"{s}{i}": v for s in sl for i, v in rd(R, "root", s).items()}; t0 = {i: (C[i[3:]][1] if tools else C[i[3:]][0]) for i in r0 if (C[i[3:]][0] == "tools") == tools and (tools or "agentic" not in C[i[3:]][0])}
    w(f"\n## {'tool calls by source' if tools else 'text by type'}: KL (documents of the reads) / D2win / D2doc / D2diag (gradient documents), % [95 %]\n\n| type | documents: reads, gradients | " + " | ".join(f"{n}{' (blind)' if n in BLIND else ''}" for n in N) + " |\n|---|---|" + "---|" * len(N))
    for t in sorted(set(t0.values()), key=lambda t: -sum(v == t for v in t0.values())):
        ids = [i for i in t0 if t0[i] == t]; b = np.array([r0[i] for i in ids]); m = typ == t; cells = []
        for n in N: r1 = {f"{s}{i}": v for s in sl for i, v in rd(R, n, s).items()}; a = np.array([r1[i] for i in ids]) - b; cells.append(f"**{f(a, b)}**" + ("".join(" / " + f(Q[q][nm.index(n)][m], k[m]) for q in ("D2win", "D2doc", "D2diag")) if m.sum() > 1 else " / -"))
        w(f"| {t} | {len(ids)}, {m.sum()} | " + " | ".join(cells) + " |")
    w(f"\n### Where the estimate's change sits ({'tools' if tools else 'text'}, {len(k)} gradient documents)\n\n| change | first order | second order, 64 window | whole document | layers apart | D2win without its 3 / 10 largest documents | median document, D2win | documents with D2win < 0 | share of |second order| in the 3 largest documents |\n|---|---|---|---|---|---|---|---|---|")
    for n in N:
        i = nm.index(n); d1, v = Q["D1"][i], Q["D2win"][i]; q = v - d1; o = np.argsort(-abs(v)); cut = lambda c: 100 * v[o[c:]].sum() / k[o[c:]].sum(); w(f"| {n} | {100 * d1.sum() / k.sum():+.1f} | {100 * q.sum() / k.sum():+.1f} | {100 * (Q['D2doc'][i] - d1).sum() / k.sum():+.1f} | {100 * (Q['D2diag'][i] - d1).sum() / k.sum():+.1f} | {cut(3):+.1f} / {cut(10):+.1f} | {100 * np.median(v / k):+.1f} | {100 * (v < 0).mean():.0f} % | {100 * np.sort(q)[::-1][:3].sum() / q.sum():.0f} % |")
    o = np.argsort(-Q["D2win"][nm.index("r0013")])[:6]; w("\nLargest documents for r0013 (type, tokens, scored, root KL a row, D1, D2win in % of the total KL): " + "; ".join(f"{typ[j]} {g[j][3]} {g[j][4]} {k[j] / max(rows[j], 1):.3f} {100 * Q['D1'][nm.index('r0013')][j] / k.sum():+.2f} {100 * Q['D2win'][nm.index('r0013')][j] / k.sum():+.2f}" for j in o))
out.close(); print(open(om).read())
