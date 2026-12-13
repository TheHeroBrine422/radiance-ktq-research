#!/usr/bin/env python3
"""summ366.py (w366, INDEX #357) -- the headline: per code and K, the time ratio to mad L16 at the same (path, T), as the
geometric mean over the trunk shapes given (time = the median over passes of each pass's median), plus the range.
    python3 summ366.py times.jsonl --shapes gate_up,down,qkv [--layer] > summary.md
--layer: also the 27B layer sums (48 GDN : 16 attention layers, bench_twopass's shapes) per code at each (path, T): ms of
trunk GEMM per decode step over the 64 layers.
"""
import argparse
import json
import math
import statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--shapes", default="gate_up,down,qkv")
ap.add_argument("--layer", action="store_true")
a = ap.parse_args()
rows = [json.loads(l) for f in a.files for l in open(f) if l.strip()]
t = defaultdict(list)
for r in rows:
    t[(r["path"], r["shape"], r["K"], r["T"], r["code"])].append(r["us"])
T = {k: st.median(v) for k, v in t.items()}
codes = [c for c in ["mad", "l24", "lut", "w2"] if any(k[4] == c for k in T)]
shapes = a.shapes.split(",")
Ks = sorted({k[2] for k in T})
cols = sorted({(k[0], k[3]) for k in T}, key=lambda x: (x[0] != "gemv", x[0], x[1]))
cols = [c for c in cols if any((c[0], s, K, c[1], "mad") in T for s in shapes for K in Ks)]

print(f"Ratio to mad L16, geometric mean over {', '.join(shapes)} [min, max]:\n")
print("| code | K | " + " | ".join(f"{p} T{tt}" if p != "wdec8" else "wdec8 (prefill decode)" for p, tt in cols) + " |")
print("|---|---|" + "---|" * len(cols))
for c in codes:
    if c == "mad":
        continue
    for K in Ks:
        cells = []
        for p, tt in cols:
            rs = [T[(p, s, K, tt, c)] / T[(p, s, K, tt, "mad")] for s in shapes if (p, s, K, tt, c) in T and (p, s, K, tt, "mad") in T]
            cells.append(f"x{math.exp(sum(map(math.log, rs)) / len(rs)):.3f} [{min(rs):.2f}, {max(rs):.2f}]" if rs else "–")
        print(f"| {c} | {K:g} | " + " | ".join(cells) + " |")

if a.layer:
    # per layer: GDN = gdn_qkv, gdn_z, ssm_out (= attn_o's shape), gate_up, down; attention = attn_qg, attn_k, attn_v (= attn_k), attn_o, gate_up, down
    gdn = ["gdn_qkv", "gdn_z", "attn_o", "gate_up", "down"]
    att = ["attn_qg", "attn_k", "attn_k", "attn_o", "gate_up", "down"]
    print("\nTrunk GEMM time per decode step (64 layers, 48 GDN : 16 attention; no head, no MoE), ms; ratio to mad:\n")
    print("| path | T | K | " + " | ".join(codes) + " | " + " | ".join(f"{c} / mad" for c in codes if c != "mad") + " |")
    print("|---|---|---|" + "---|" * (2 * len(codes) - 1))
    for p, tt in cols:
        if p == "wdec8":
            continue
        for K in Ks:
            ms = {}
            for c in codes:
                try:
                    ms[c] = (48 * sum(T[(p, s, K, tt, c)] for s in gdn) + 16 * sum(T[(p, s, K, tt, c)] for s in att)) / 1000
                except KeyError:
                    ms[c] = None
            if ms.get("mad") is None:
                continue
            print(f"| {p} | {tt} | {K:g} | " + " | ".join(f"{ms[c]:.2f}" if ms[c] else "–" for c in codes) + " | "
                  + " | ".join(f"x{ms[c] / ms['mad']:.3f}" if ms[c] else "–" for c in codes if c != "mad") + " |")
