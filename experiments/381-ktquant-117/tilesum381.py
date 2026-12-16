#!/usr/bin/env python3
"""tilesum381.py DIR [ktq1 ktq2 v101 v102 old1 old2] -- merge the mirrored tile-timing runs (run_tiletime381.sh) into one table: per rate the mean of the two
ktquant runs (f16 search = qtf2_v11; f32 = its reference), of our two v10 runs and of our two 'old' runs, and the ratios."""
import json, os, sys
d = sys.argv[1]
def rd(n):
    out = {}
    p = f"{d}/{n}.jsonl"
    if not os.path.exists(p): return out
    for l in open(p):
        if not l.startswith("{"): continue
        j = json.loads(l)
        out[float(j["K"])] = (j.get("f16_tiles_per_s", j.get("tiles_per_s")), j.get("f32_tiles_per_s"))
    return out
R = {n: rd(n) for n in ("ktq1", "ktq2", "v101", "v102", "old1", "old2")}
mean = lambda a, b, i=0: None if a is None or b is None else (a[i] + b[i]) / 2
print("| K | ktq v11 f16 | ktq f32 ref | ours v10 | ours old (v1 frac + stock int) | ktq/v10 | ktq/old |\n|---|---|---|---|---|---|---|")
for K in sorted(R["ktq1"]):
    k = mean(R["ktq1"].get(K), R["ktq2"].get(K)); kf = mean(R["ktq1"].get(K), R["ktq2"].get(K), 1)
    v = mean(R["v101"].get(K), R["v102"].get(K)); o = mean(R["old1"].get(K), R["old2"].get(K))
    f = lambda x: "-" if x is None else f"{x:,.0f}"
    print(f"| {K:g} | {f(k)} | {f(kf)} | {f(v)} | {f(o)} | {'-' if not (k and v) else f'{k / v:.2f}'} | {'-' if not (k and o) else f'{k / o:.2f}'} |")
