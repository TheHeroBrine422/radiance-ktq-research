#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana375.py GOLD A.rows B.rows [OUT.json] (w375, INDEX #365) -- two --kld-ref reads of one golden compared: rows ([rows, 4] f32 kl,
nll_q, nll_p, top1 from radiance's --kld-out .rows) bitwise overall and per document; max per-row |KL difference|; KL mean on scored
rows (GOLD/gen.u8) of each read and B / A; the paired per-document ratio of scored-KL sums (B / A) with a 90 % document-bootstrap CI
(2000 draws, seed 375) and the Hodges-Lehmann median of per-document log ratios. Tiers (AGENTS.md): bitwise; exact (|rel| < 1e-5);
rounding-level (|rel| < 0.1 % and the CI covers 1); else not equivalent."""
import json, sys
import numpy as np

G, fa, fb = sys.argv[1:4]
out = sys.argv[4] if len(sys.argv) > 4 else None
k = json.load(open(f"{G}/kld.json"))
gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
A = np.fromfile(fa, np.float32).reshape(-1, 4)
B = np.fromfile(fb, np.float32).reshape(-1, 4)
assert len(A) == len(B) == k["rows"] == len(gen), (len(A), len(B), k["rows"], len(gen))
sa, sb, same = [], [], 0
for d in k["docs"]:
    n = d["tokens"] - 1 - d["score_from"]
    sl = slice(d["row0"], d["row0"] + n)
    same += bool(np.array_equal(A[sl].view(np.uint32), B[sl].view(np.uint32)))
    m = gen[sl]
    sa.append(float(A[sl, 0][m].astype(np.float64).sum())); sb.append(float(B[sl, 0][m].astype(np.float64).sum()))
sa, sb = np.array(sa), np.array(sb)
keep = sa > 0
rng = np.random.default_rng(375)
idx = rng.integers(0, keep.sum(), size=(2000, keep.sum()))
ra, rb = sa[keep], sb[keep]
boot = rb[idx].sum(1) / ra[idx].sum(1)
lr = np.log(np.maximum(rb, 1e-30) / ra)
ka, kb = float(A[gen, 0].astype(np.float64).mean()), float(B[gen, 0].astype(np.float64).mean())
rel = (kb - ka) / ka
lo, hi = float(np.percentile(boot, 5)), float(np.percentile(boot, 95))
r = {"rows": int(len(A)), "scored_rows": int(gen.sum()), "docs": len(k["docs"]), "docs_bitwise": same,
     "bitwise_all": bool(A.tobytes() == B.tobytes()),
     "max_abs_row_kl_diff": float(np.abs(A[:, 0] - B[:, 0]).max()),
     "max_abs_row_kl_diff_scored": float(np.abs(A[gen, 0] - B[gen, 0]).max()),
     "kl_scored_a": ka, "kl_scored_b": kb, "kl_rel_diff_b_over_a": rel,
     "ratio_of_doc_sums": float(rb.sum() / ra.sum()), "ratio_ci90": [lo, hi],
     "hl_doc_ratio": float(np.exp(np.median((lr[:, None] + lr[None, :]) / 2))) if len(lr) < 3000 else float(np.exp(np.median(lr))),
     "docs_b_worse": int((rb > ra).sum()), "docs_b_better": int((rb < ra).sum())}
r["tier"] = ("bitwise" if r["bitwise_all"] else "exact (1e-5)" if abs(rel) < 1e-5 else
             "rounding-level" if abs(rel) < 1e-3 and lo <= 1 <= hi else "NOT equivalent at rounding level")
print(json.dumps(r, indent=1))
if out: json.dump(r, open(out, "w"), indent=1)
