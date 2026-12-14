#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""sum375.py DIR [OUT.json] (w375, INDEX #365) -- the speed rows of bench.sh / run375.sh benchset (w286's bench61.py jsonl, one file
a row: TAG = ARM-SET-DF-PASS[-tp2]) summarised: per unit (prefill CTX: tok/s = prompt / server TTFT; decode CTX batch 1 and concurrent
streams B: the server's ms per decode step and tokens per step, from its metrics) the median of the timed runs, per arm and pass, and
the ratio int8 / mad (or i8 / base) as the mean of the two passes' ratios with both passes shown."""
import collections, glob, json, os, re, statistics, sys

d = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
rows = collections.defaultdict(dict)   # (df, sfx) -> {(arm, pass): {unit: value}}
for f in sorted(glob.glob(f"{d}/*.jsonl")):
    tag = os.path.basename(f)[:-6]
    m = re.fullmatch(r"(\w+?)-(\w+)-(on|off)-([AB])(-tp2)?", tag) or re.fullmatch(r"(\w+?)-(on|off)-([AB])(-tp2)?", tag)
    if not m: continue
    g = m.groups()
    arm, df, ps, sfx = (g[0], g[2], g[3], g[4] or "") if len(g) == 5 else (g[0], g[1], g[2], g[3] or "")
    units = collections.defaultdict(list)
    for l in open(f):
        j = json.loads(l)
        if j.get("warmup"): continue
        if j["kind"] == "prefill":
            units[f"prefill {j['ctx']} tok/s"].append(j["prefill_tok_s"])
        else:
            key = f"decode ctx {j['ctx']}" if j["kind"] == "decode" else f"{j['batch']} streams"
            if j.get("srv_ms_per_decode_step"): units[f"{key} ms/step"].append(j["srv_ms_per_decode_step"])
            if df == "on" and j.get("srv_tokens_per_decode_step"): units[f"{key} tok/step"].append(j["srv_tokens_per_decode_step"])
            if j.get("srv_ms_per_decode_step") and j.get("srv_tokens_per_decode_step"):
                units[f"{key} tok/s"].append(1e3 * j["srv_tokens_per_decode_step"] / j["srv_ms_per_decode_step"])
    rows[(df, sfx)][(arm, ps)] = {u: statistics.median(v) for u, v in units.items()}
res = {}
for (df, sfx), arms in sorted(rows.items()):
    names = sorted({a for a, _ in arms})
    ref = "mad" if "mad" in names else "base" if "base" in names else names[0]
    other = [a for a in names if a != ref]
    if not other: continue
    o = other[0]
    units = sorted({u for v in arms.values() for u in v})
    tab = {}
    print(f"\n== DFlash2 {df}{sfx}: {o} / {ref} ==")
    print(f"{'unit':28s} {ref+' A':>9s} {ref+' B':>9s} {o+' A':>9s} {o+' B':>9s}  ratio (A, B)")
    for u in units:
        v = [arms.get((a, p), {}).get(u) for a, p in ((ref, "A"), (ref, "B"), (o, "A"), (o, "B"))]
        rr = [v[2] / v[0] if v[0] and v[2] else None, v[3] / v[1] if v[1] and v[3] else None]
        rm = statistics.mean([r for r in rr if r]) if any(rr) else None
        tab[u] = {"values": v, "ratio_A": rr[0], "ratio_B": rr[1], "ratio": rm}
        fmt = lambda x: f"{x:9.2f}" if x is not None else f"{'-':>9s}"
        print(f"{u:28s} {''.join(fmt(x) for x in v)}  {rm if rm is None else round(rm, 4)} ({', '.join('-' if r is None else str(round(r, 4)) for r in rr)})")
    res[f"df-{df}{sfx}"] = {"ref": ref, "other": o, "units": tab}
if out: json.dump(res, open(out, "w"), indent=1)
