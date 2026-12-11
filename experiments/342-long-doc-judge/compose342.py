#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""compose342.py LD_DIR (VM) -- w342: composition tables of LD from manifest.jsonl / rejects.jsonl / the candidate stats: docs, tokens, scored rows per cell and source, length histogram, halves, dedup (candidates, rejected, overlap of accepted).
Prints markdown; writes composition.json beside the manifest."""
import collections, json, sys
D = sys.argv[1]; man = [json.loads(l) for l in open(f"{D}/manifest.jsonl")]; rej = [json.loads(l) for l in open(f"{D}/rejects.jsonl")]
BINS = [(65536, 80000), (80000, 100000), (100000, 128000), (128000, 160000), (160000, 200000), (200000, 262144)]
def b(n): return next(f"{lo // 1000}-{hi // 1000}k" for lo, hi in BINS if lo <= n < hi)
out = {}
def tab(rows, head):
    print("| " + " | ".join(head) + " |"); print("|" + "---|" * len(head))
    for r in rows: print("| " + " | ".join(str(x) for x in r) + " |")
cells = collections.defaultdict(lambda: [0, 0, 0, 0, 0]); srcs = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
for m in man:
    for t, k in ((cells, m["cell"]), (srcs, (m["cell"], m["source"] if not m["source"].startswith("github/") else "github repos"))):
        x = t[k]; x[0] += 1; x[1] += m["tokens"]; x[2] += m["gen_rows"]; x[3] += m["half"] == "A"; x[4] += m["cut"] is True
print("### per cell"); tab([(k, v[0], f"{v[1]:,}", f"{v[2]:,}", f"{100 * v[2] / v[1]:.0f} %", v[3], v[0] - v[3], v[4]) for k, v in sorted(cells.items())] +
                       [("**all**", len(man), f"{sum(m['tokens'] for m in man):,}", f"{sum(m['gen_rows'] for m in man):,}", f"{100 * sum(m['gen_rows'] for m in man) / sum(m['tokens'] for m in man):.0f} %", sum(m["half"] == "A" for m in man), sum(m["half"] == "B" for m in man), sum(m["cut"] is True for m in man))],
                       ["cell", "docs", "tokens", "scored rows", "scored share", "A docs", "B docs", "cut to fit"])
print("\n### per source"); tab([(k[0], k[1], v[0], f"{v[1]:,}", f"{v[2]:,}", v[3], v[4]) for k, v in sorted(srcs.items())], ["cell", "source", "docs", "tokens", "scored rows", "A docs", "cut"])
H = collections.defaultdict(lambda: collections.Counter())
for m in man: H[m["cell"]][b(m["tokens"])] += 1
print("\n### length histogram (docs by token count)"); tab([(c, *[H[c][f"{lo // 1000}-{hi // 1000}k"] for lo, hi in BINS], sum(H[c].values())) for c in sorted(H)] + [("**all**", *[sum(H[c][f"{lo // 1000}-{hi // 1000}k"] for c in H) for lo, hi in BINS], len(man))], ["cell"] + [f"{lo // 1000}-{hi // 1000}k" for lo, hi in BINS] + ["all"])
# half A / B per band
HA = collections.defaultdict(lambda: [0, 0, 0])
for m in man: x = HA[m["half"]]; x[0] += 1; x[1] += m["tokens"]; x[2] += m["gen_rows"]
print("\n### halves"); tab([(h, v[0], f"{v[1]:,}", f"{v[2]:,}") for h, v in sorted(HA.items())], ["half", "docs", "tokens", "scored rows"])
# dedup
rs = collections.defaultdict(lambda: collections.Counter())
for r in rej: rs[(r["cell"], r["src_id"])][r["reason"]] += 1
ac = collections.Counter((m["cell"], m["src_id"]) for m in man)
keys = sorted(set(rs) | set(ac))
print("\n### dedup gate (candidates that reached it; rejected = dup / few-gen-rows)"); tab([(k[0], k[1], ac[k], sum(rs[k].values()), dict(rs[k])) for k in keys], ["cell", "source", "accepted", "rejected", "reasons"])
print(f"\naccepted documents' overlap (sampled 13-gram windows; text limit 3 % index / 2 % golden, chat 30 % / 10 %): max index fraction {max(m['dd']['ext_frac'] for m in man):.4f}, max golden fraction {max(m['dd']['gold_frac'] for m in man):.4f}, max internal {max(m['dd']['int_frac'] for m in man):.4f}")
for kind in ("text", "chat"):
    s = [m for m in man if m["kind"] == kind]
    print(f"  {kind}: {len(s)} docs, ext frac median {sorted(m['dd']['ext_frac'] for m in s)[len(s) // 2]:.4f} max {max(m['dd']['ext_frac'] for m in s):.4f}; golden frac median {sorted(m['dd']['gold_frac'] for m in s)[len(s) // 2]:.4f} max {max(m['dd']['gold_frac'] for m in s):.4f}")
print(f"rejected: {len(rej)} candidates evaluated (dup {sum(r['reason'] == 'dup' for r in rej)}, few-gen-rows {sum(r['reason'] != 'dup' for r in rej)})")
json.dump({"cells": {k: v for k, v in cells.items()}, "docs": len(man)}, open(f"{D}/composition.json", "w"), indent=1)
