#!/usr/bin/env python3
"""cmpbase380.py [data/w380] -- geometric-mean ratios (per family) between the baseline.json variants: ours-prod / ktq-signs, ours-noblk / ktq-signs, ours-noblk / ktq-own, ktq-own / ktq-signs, ours-prod / ours-noblk."""
import json, math, collections, sys
d = sys.argv[1] if len(sys.argv) > 1 else "data/w380"
b = json.load(open(f"{d}/baseline.json"))["entries"]; bs = json.load(open(f"{d}/bench-set.json")); fam = {t["tag"]: t["family"] for t in bs["tensors"]}
def cmp(A, B):
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, m in b[A].items():
        n = b[B].get(k)
        if not n: continue
        for x in ("proxy_hin", "proxy_2s", "rel_err"):
            r = m[x] / n[x]; out["all"][x].append(r); out[fam[k.split("|")[0]]][x].append(r)
    print(f"{A} / {B}")
    for f, dd in out.items(): print(f"  {f:12s} n={len(dd['proxy_hin']):2d} " + "  ".join(f"{x} {math.exp(sum(map(math.log, v)) / len(v)):.4f} [{min(v):.4f},{max(v):.4f}]" for x, v in dd.items()))
for A, B in (("ours-prod", "ktq-signs"), ("ours-noblk", "ktq-signs"), ("ours-noblk", "ktq-own"), ("ktq-own", "ktq-signs"), ("ours-prod", "ours-noblk")): cmp(A, B)
