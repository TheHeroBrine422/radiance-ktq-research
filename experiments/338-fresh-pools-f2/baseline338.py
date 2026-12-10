#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""baseline338.py (VM or box2) -- w338: absolute scored KL of the shipped 2.50 on F2-CX A / F2-XC A (and, for context, the same read on F-CX A / F-XC A from w323) from the ev338 / ev323 per-document files.
mean = sum(kl_sum) / sum(scored rows) (the row-weighted scored KL); 90 % document-bootstrap CI of that ratio (2000 resamples, seed 338); per-document median / 90th percentile of the document means; tail: the share of the KL mass in the 5 / 10 heaviest
documents and the documents above 3x the pool mean. Writes baseline.json beside the argument.  python3 baseline338.py OUT.json NAME=PATH.json ..."""
import json, sys
import numpy as np
out = sys.argv[1]; res = {}
rng = np.random.default_rng(338)
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1); d = json.load(open(path)); docs = d["docs"]
    k = np.array([x["kl_sum"] for x in docs]); n = np.array([x["rows"] for x in docs], float); mean = k.sum() / n.sum()
    idx = rng.integers(0, len(docs), (2000, len(docs))); bs = k[idx].sum(1) / n[idx].sum(1)
    dm = k / np.maximum(n, 1); order = np.argsort(-k)
    res[name] = {"docs": len(docs), "rows": int(n.sum()), "kl_row_file": d["kl_row"], "mean_scored_kl": float(mean), "ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
                 "doc_mean_median": float(np.median(dm)), "doc_mean_p90": float(np.percentile(dm, 90)), "top5_mass_share": float(k[order[:5]].sum() / k.sum()), "top10_mass_share": float(k[order[:10]].sum() / k.sum()),
                 "docs_above_3x_mean": int((dm > 3 * mean).sum()), "heaviest_doc_index": [int(docs[i]["i"]) for i in order[:5]]}
    print(name, json.dumps(res[name]))
json.dump(res, open(out, "w"), indent=1)
