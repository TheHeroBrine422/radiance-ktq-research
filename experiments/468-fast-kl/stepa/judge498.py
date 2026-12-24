#!/usr/bin/env python3
"""judge498.py POSDIR OUT.md [DIR of typical.py] (CPU) -- the fresh slice JT: the loop's end map (N) against its start D1, two draws each (and uniform where read).  PREREG-A.md part B: the TYPICAL document decides (tools/eval/typical.py of research main), pooled and tail guard beside it."""
import os, sys
import numpy as np
D, om = sys.argv[1:3]; sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else "/workspace/radiance-ktq-research/tools/eval")
from typical import stat  # noqa: E402
I = np.load(f"{D}/index.npz", allow_pickle=True); n = len(I["part"]); X = {k[:-4]: np.bincount(I["doc"], np.load(f"{D}/{k}")["kl"].astype(float), n) for k in sorted(os.listdir(D)) if k.endswith(".npz") and k != "index.npz"}; G = {p: np.nonzero(I["part"] == p)[0] for p in ("text", "own-tools", "own-agent")}; out = open(om, "w"); w = lambda s="": print(s, file=out)
w("Each cell: **typical document %** (HL) [95 %] (draw a / draw b); pooled %; documents better; tail: excess mass above 1.5x\n\n| pair | " + " | ".join(f"{g} ({len(i)})" for g, i in G.items()) + " |\n|---|---|---|---|"); V = {}
for a, b in (("N", "D1"), ("D1", "U"), ("N", "U")):
    ds = [d for d in "ab" if f"{a}-{d}" in X and f"{b}-{d}" in X]; o = []
    if not ds: continue
    for g, i in G.items():
        s = stat([X[f"{a}-{d}"][i] for d in ds], [X[f"{b}-{d}"][i] for d in ds]); e = [stat([X[f"{a}-{d}"][i]], [X[f"{b}-{d}"][i]], boots=2)["hl"] for d in ds]; V[a, b, g] = s, e; o.append(f"**{s['hl']:+.1f}** [{s['lo']:+.1f}, {s['hi']:+.1f}] ({' / '.join(f'{x:+.1f}' for x in e)}); {s['pooled']:+.1f}; {s['better']} of {s['n']}; {s['excess']:.2f} %")
    w(f"| {a} / {b} | " + " | ".join(o) + " |")
w("\nLuck, draw b over draw a, typical document: " + "; ".join(f"{m} " + ", ".join(f"{g} {stat([X[m + '-b'][i]], [X[m + '-a'][i]], boots=2)['hl']:+.1f} %" for g, i in G.items()) for m in ("D1", "N", "U") if f"{m}-b" in X and f"{m}-a" in X))
if ("N", "D1", "text") in V:
    s, e = V["N", "D1", "text"]; bad = [g for g in ("own-tools", "own-agent") if V["N", "D1", g][0]["hl"] > 5 and V["N", "D1", g][0]["lo"] > 0]
    w(f"\n**Verdict by the rule: {'the loop adds to D1 on text' if s['hi'] < 0 and len(e) == 2 and max(e) < 0 else 'the loop makes D1 worse on text' if s['lo'] > 0 else 'no gain over D1 shown on text'}{'; worse on ' + ' and '.join(bad) if bad else ''}{'; TAIL GUARD fires on text' if s['excess'] > .5 else ''}.**")
out.close(); print(open(om).read())
