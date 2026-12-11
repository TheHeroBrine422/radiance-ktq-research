#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""golden_stats342.py (box2, CPU) -- w342: descriptive statistics of the LD golden (bf16 teacher) on scored rows: mean NLL of the written token (rows.f32 column 0) and mean teacher entropy (column 1) per cell and per position band
(0-8k, 8-16k, 16-32k, 32-64k, 64-128k, 128k+), scored rows only. Writes /data/q27/pools342/ld/golden-stats.json and prints a markdown table. No half split is read separately (all 60 documents, teacher-side numbers only)."""
import json, numpy as np
G = "/data/q27/pools342/ld/golden"; m = json.load(open(f"{G}/kld.json")); meta = [json.loads(l) for l in open(f"{G}/corpus.meta.jsonl")]
rows = np.fromfile(f"{G}/rows.f32", np.float32).reshape(-1, 3); gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
BANDS = [(0, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (65536, 131072), (131072, 10 ** 9)]; names = ["0-8k", "8-16k", "16-32k", "32-64k", "64-128k", "128k+"]
acc = {}
for d, mm in zip(m["docs"], meta):
    r0, n = d["row0"], d["tokens"] - 1; pos = np.arange(n) + 1; g = gen[r0:r0 + n]; x = rows[r0:r0 + n]
    for cell in (mm["cell"], "all"):
        for (lo, hi), nm in zip(BANDS, names):
            s = g & (pos >= lo) & (pos < hi)
            if s.any():
                a = acc.setdefault((cell, nm), [0, 0.0, 0.0]); a[0] += int(s.sum()); a[1] += float(x[s, 0].sum()); a[2] += float(x[s, 1].sum())
cells = sorted({k[0] for k in acc} - {"all"}) + ["all"]
print("| cell | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
for c in cells: print(f"| {c} | " + " | ".join(f"{acc[(c, nm)][1] / acc[(c, nm)][0]:.3f} / {acc[(c, nm)][2] / acc[(c, nm)][0]:.3f} ({acc[(c, nm)][0] / 1000:.0f}k)" if (c, nm) in acc else "-" for nm in names) + " |")
json.dump({f"{k[0]}|{k[1]}": {"rows": v[0], "nll": v[1] / v[0], "entropy": v[2] / v[0]} for k, v in acc.items()}, open("/data/q27/pools342/ld/golden-stats.json", "w"), indent=1)
