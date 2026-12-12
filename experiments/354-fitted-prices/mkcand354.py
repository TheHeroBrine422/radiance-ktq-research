#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkcand354.py MAPDIR OUTDIR (w354) -- the K-1/2 / K+1/2 candidate maps per shipped size: for every trunk unit of the shipped SIZE level (map214.json 'rate'),
K' = K -/+ 0.5 clipped to the menu [KMIN, KMAX]; written as quantmix327 KTSVs (HF key<TAB>K, every trunk key; stacked units give each member the unit's K)
OUTDIR/cand-<SIZE><m|p>_full_K.tsv and a summary OUTDIR/cand354.json (per size: units clipped, mean K)."""
import json, os, sys

KMIN, KMAX = 1.0, 7.0
SIZES = ("2.50", "3.00", "4.00")
mapdir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
summ = {}
for size in SIZES:
    m = json.load(open(f"{mapdir}/map-{size}.json"))["weights"]
    for tag, d in (("m", -0.5), ("p", +0.5)):
        lines, clipped, nb, nn = [], 0, 0.0, 0
        for unit, v in m.items():
            K = min(KMAX, max(KMIN, v["rate"] + d))
            clipped += K != v["rate"] + d
            n = v["rows"] * v["cols"]; nb += n * K; nn += n
            for key in v["keys"]: lines.append(f"{key}\t{K:g}")
        p = f"{out}/cand-{size}{tag}_full_K.tsv"
        open(p + ".part", "w").write("\n".join(lines) + "\n"); os.replace(p + ".part", p)
        summ[f"{size}{tag}"] = {"keys": len(lines), "units": len(m), "clipped_units": clipped, "mean_K": nb / nn}
json.dump(summ, open(f"{out}/cand354.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
