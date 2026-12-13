#!/usr/bin/env python3
"""agg366.py (w366, INDEX #357) -- bench_codes366 timings (jsonl) -> markdown tables: per (path, shape, K, T) each code's
time (median over passes of the per-pass medians), its ratio to mad L16 at the same point, the pass spread, and the
weight's GB/s against the card's DRAM bandwidth (RX 9070 XT / R9700: 640 GB/s).
    python3 agg366.py times.jsonl [more.jsonl ...] > table.md
"""
import json
import statistics as st
import sys
from collections import defaultdict

BW = 640.0
rows = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]
by = defaultdict(list)
for r in rows:
    by[(r["path"], r["shape"], r["K"], r["T"], r["code"])].append(r)

codes = []
for r in rows:
    if r["code"] not in codes:
        codes.append(r["code"])
keys = sorted({k[:4] for k in by}, key=lambda k: (k[0], k[1], k[2], k[3]))


def med(c, k):
    v = by.get(k + (c,))
    if not v:
        return None, None, None
    us = [x["us"] for x in v]
    return st.median(us), (max(us) - min(us)) / st.median(us), v[0]["GBps"] * v[0]["us"] / st.median(us)


print("| path | shape | K | T | " + " | ".join(f"{c} us" for c in codes) + " | " + " | ".join(f"{c} / mad" for c in codes if c != "mad")
      + " | mad GB/s (% of 640) | max pass spread |")
print("|" + "---|" * (4 + 2 * len(codes) - 1 + 2))
for k in keys:
    m0, _, gb0 = med("mad", k)
    us, ratios, spread = [], [], 0.0
    for c in codes:
        u, s, _ = med(c, k)
        us.append(f"{u:.1f}" if u else "–")
        if s:
            spread = max(spread, s)
        if c != "mad":
            ratios.append(f"x{u / m0:.3f}" if u and m0 else "–")
    gbs = f"{gb0:.0f} ({100 * gb0 / BW:.0f} %)" if gb0 else "–"
    print(f"| {k[0]} | {k[1]} | {k[2]:g} | {k[3]} | " + " | ".join(us) + " | " + " | ".join(ratios) + f" | {gbs} | {100 * spread:.1f} % |")
