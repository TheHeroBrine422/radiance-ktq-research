#!/usr/bin/env python3
"""bands346.py GOLDEN BASE.rows ARM.rows [LABEL] (w346; VM) -- drift of an arm vs a base read over context position: per position band, mean scored KL of each arm and the ratio of means with a
90 % document-bootstrap CI (documents that reach the band), plus the absolute change per scored row. Bands by position in the document (row j predicts token j + 1: context j + 1)."""
import json, sys
import numpy as np
G, fa, fb = sys.argv[1:4]; lab = sys.argv[4] if len(sys.argv) > 4 else ""
m = json.load(open(f"{G}/kld.json")); gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
A = np.fromfile(fa, np.float32).reshape(-1, 4)[:, 0].astype(np.float64); B = np.fromfile(fb, np.float32).reshape(-1, 4)[:, 0].astype(np.float64)
BANDS = [(0, 2048), (2048, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (65536, 131072), (131072, 10 ** 9)]
rng = np.random.default_rng(346); rows = []
for lo, hi in BANDS:
    sa, sb, n = [], [], []
    for d in m["docs"]:
        sl = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); g = gen[sl]; pos = np.arange(len(g)) + 1 + d["score_from"]
        sel = g & (pos >= lo) & (pos < hi)
        if sel.sum() > 0: sa.append(A[sl][sel].sum()); sb.append(B[sl][sel].sum()); n.append(int(sel.sum()))
    if not n: continue
    sa, sb, n = np.array(sa), np.array(sb), np.array(n)
    idx = rng.integers(0, len(n), (3000, len(n))); r = sb[idx].sum(1) / sa[idx].sum(1)
    rows.append({"band": f"{lo}-{hi if hi < 10 ** 9 else 'end'}", "docs": len(n), "rows": int(n.sum()), "base_kl": float(sa.sum() / n.sum()), "arm_kl": float(sb.sum() / n.sum()), "ratio": float(sb.sum() / sa.sum()),
                 "ci90": [float(np.percentile(r, 5)), float(np.percentile(r, 95))], "abs_change_per_row": float((sb.sum() - sa.sum()) / n.sum())})
print(f"### {lab}\n| position band | docs | scored rows | base KL | arm KL | ratio of means [90 % CI] | abs change / row |\n|---|---|---|---|---|---|---|")
for x in rows: print(f"| {x['band']} | {x['docs']} | {x['rows']:,} | {x['base_kl']:.5f} | {x['arm_kl']:.5f} | {x['ratio']:.4f} [{x['ci90'][0]:.4f}, {x['ci90'][1]:.4f}] | {x['abs_change_per_row']:+.5f} |")
json.dump(rows, open(f"/tmp/bands346-{lab.replace(' ', '_').replace('/', '-')}.json", "w"))
