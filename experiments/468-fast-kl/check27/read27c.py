#!/usr/bin/env python3
"""read27c.py CHECK.npz KLROW.npy ROWS.json AGG_P1.npz OUT.md (no card): PREREG.md's four readings."""
import json, sys
import numpy as np
C, R, A = np.load(sys.argv[1]), json.load(open(sys.argv[3])), np.load(sys.argv[4]); off = np.asarray(R["offsets"]); g = np.add.reduceat(np.load(sys.argv[2]).astype(float), off[:-1]); K = dict(zip(C["names"].tolist(), C["kl"])); k = K["root"]; out = open(sys.argv[5], "w"); w = lambda s: print(s, file=out)
rng = np.random.default_rng(27); B = rng.integers(0, len(k), (8000, len(k))); f = lambda v, b=k: (100 * v.sum() / b.sum(), float((100 * v[B].sum(1) / b[B].sum(1)).std())); s = lambda q: f"{q[0]:+.2f} ± {q[1]:.2f}"; assert [int(d) for d in C["doc"]] == R["docs"]
w(f"1. Root on the same documents: {k.sum() / C['rows'].sum():.5f} here, {g.sum() / C['rows'].sum():.5f} in the gradient pass ({100 * (k.sum() / g.sum() - 1):+.3f} %; largest document {100 * abs(k / g - 1).max():.2f} %).\n")
n = A["names"].tolist(); pk = A["point_kl"]; E = lambda m, q: A["D1"][n.index(m)].sum(0) + (A["Q_" + q][n.index(m)] if q else 0)
w("| change | real KL, same documents | D2win | D2doc | D1 | D2win - real | D2doc - real |\n|---|---|---|---|---|---|---|")
for m in ("r13g05", "r0064"): d = K[m] - k; w(f"| {m} | **{s(f(d))}** | {s(f(E(m, 'win')))} | {s(f(E(m, 'doc')))} | {s(f(E(m, None)))} | {s(f(E(m, 'win') - d))} | {s(f(E(m, 'doc') - d))} |")
p, q = K["r13g05+1/4"] - k, K["r13g05-1/4"] - k; a, b = 2 * (p - q), 8 * (p + q); d = K["r13g05"] - k; Q = lambda x: A["Q_" + x][n.index("r13g05")]
w(f"\nr13g05 at t = +1/4: {s(f(p))} %, t = -1/4: {s(f(q))} %, t = 1: {s(f(d))} %\n\n| | from real KL | estimate | difference |\n|---|---|---|---|\n| slope a | {s(f(a))} | D1 {s(f(E('r13g05', None)))} | {s(f(E('r13g05', None) - a))} |\n| curvature b | {s(f(b))} | 64 window {s(f(Q('win')))} | {s(f(Q('win') - b))} |\n| | | document {s(f(Q('doc')))} | {s(f(Q('doc') - b))} |\n| KL at t = 1 | {s(f(d))} | a + b {s(f(a + b))} | {s(f(a + b - d))} |")
out.close(); print(open(sys.argv[5]).read())
