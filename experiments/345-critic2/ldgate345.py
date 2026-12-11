#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ldgate345.py OUT.json [EXTRA_PAIRS.json] (w345 X0.4, box2 CPU) -- LD-A paired reads with and without the tokenizer-mismatch document (pallets/jinja, LD golden doc 14 =
f342-ld-0014: 13 of 180,686 token ids differ from HF's tokenizer; 26 % of the shipped 2.50's LD-A KL mass, #330). For each pair: HL (90 % CI), ratio of means, mean log ratio
(90 % CI), all docs vs doc 14 dropped, and doc 14's own ratio. Pre-registration for every later LD-A gate (X2 / X4 / X8 / X9): HL and mean-log both reported with doc 14
flagged; a gate passes only if it passes both with and without doc 14."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import robust_paired as rp
R = "/data/q27/w343/reads"; DOC = 14
PAIRS = [("V1.1 vs shipped (radiance)", "rad-base2.50", "rad-v11-2.50"), ("A8 vs shipped (python 8k)", "ld8-base", "ld8-A8"), ("ctl8k vs shipped (python 8k)", "ld8-base", "ld8-ctl8k"),
         ("A8 vs ctl8k (python 8k)", "ld8-ctl8k", "ld8-A8"), ("python-8k vs radiance, shipped", "rad-base2.50", "ld8-base")]
if len(sys.argv) > 2: PAIRS += [tuple(x) for x in json.load(open(sys.argv[2]))]


def docs(d):
    p = d if d.startswith("/") else f"{R}/{d}"; p = f"{p}/eval-ldA.json"
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0} if os.path.exists(p) else None


def stat(A_, B_, drop):
    ks = sorted(k for k in set(A_) & set(B_) if not (drop and k == DOC))
    A = np.array([A_[k][0] for k in ks]); B = np.array([B_[k][0] for k in ks]); N = np.array([A_[k][1] for k in ks], float)
    c = rp.compare(A, B, N); lr = np.log(B / A); rng = np.random.default_rng(0); bs = [lr[rng.integers(0, len(lr), len(lr))].mean() for _ in range(2000)]
    return {"docs": len(ks), "hl": round(c["ratio"], 4), "ci": [round(x, 4) for x in c["ci"]], "rom": round(c["ratio_of_means"], 4), "mlr": round(float(lr.mean()), 4),
            "mlr_ci": [round(float(np.percentile(bs, 5)), 4), round(float(np.percentile(bs, 95)), 4)]}


out = []
for name, a, b in PAIRS:
    A_, B_ = docs(a), docs(b)
    if A_ is None or B_ is None: out.append({"name": name, "pending": True}); print(name, "pending"); continue
    r = {"name": name, "a": a, "b": b, "all": stat(A_, B_, False), "drop14": stat(A_, B_, True),
         "doc14_ratio": round(B_[DOC][0] / A_[DOC][0], 4) if DOC in A_ and DOC in B_ else None, "doc14_mass_share_a": round(A_[DOC][0] / sum(v[0] for v in A_.values()), 4) if DOC in A_ else None}
    out.append(r); print(json.dumps(r))
json.dump(out, open(sys.argv[1], "w"), indent=1)
