#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""pairchk350.py RUNDIR (w350, INDEX #338) -- sketch-free cross-check of |G|^2 from qad350's in-run pairs (every 5th document vs the one before it:
exact <g_d, g_prev> in fp32/fp64): |G|^2 ~ sum exact dot / sum n_a n_b (distinct documents: unbiased, noisy), 90 % bootstrap over pairs; the same pairs'
sketch dots beside it; cosine between the paired documents; the exact per-step |G_step|^2 (meas347 step records: median vs mean = the heavy tail)."""
import json, os, sys
import numpy as np

d = sys.argv[1]
R = [json.loads(l) for l in open(os.path.join(d, "sk350.jsonl")) if l.strip()]; by = {r["n"]: r for r in R}
P = [(r, by[r["chk"]["prev_n"]]) for r in R if "chk" in r and r["chk"]["prev_n"] in by]
ex = np.array([sum(r["chk"]["dot"]) for r, p in P]); sk = np.array([sum(r["chk"]["sk_dot"]) for r, p in P]); nn = np.array([r["rows"] * p["rows"] for r, p in P], float)
rng = np.random.default_rng(0)


def ci(v, w):
    b = [v[i].sum() / w[i].sum() for i in (rng.integers(0, len(v), len(v)) for _ in range(2000))]
    return [float(x) for x in np.quantile(b, [0.05, 0.95])]


cos = np.array([sum(r["chk"]["dot"]) / np.sqrt(sum(r["sq"]) * sum(p["sq"])) for r, p in P])
st = [json.loads(l) for l in open(os.path.join(d, "meas347.jsonl")) if l.strip()]; st = [r for r in st if r["kind"] == "step" and r["rows"] > 0]
gs = np.array([sum(r["G_sq"]) for r in st]); rows = np.array([r["rows"] for r in st], float)
out = {"pairs": len(P), "pairs_with_doc_over_32k": int(sum(max(r["rows"], p["rows"]) > 32768 for r, p in P)),
       "G2_exact_pairs": float(ex.sum() / nn.sum()), "G2_exact_pairs_ci90": ci(ex, nn), "G2_sketch_same_pairs": float(sk.sum() / nn.sum()), "G2_sketch_same_pairs_ci90": ci(sk, nn),
       "pair_cos_mean": float(cos.mean()), "pair_cos_median": float(np.median(cos)), "pair_cos_p5_p95": [float(x) for x in np.quantile(cos, [0.05, 0.95])],
       "step_Gsq_mean": float(gs.mean()), "step_Gsq_median": float(np.median(gs)), "step_rows_mean": float(rows.mean()),
       "trSigma_row_from_step_median": float(np.median(gs * rows)), "trSigma_row_from_step_mean": float(np.mean(gs * rows))}
print(json.dumps(out, indent=1))
