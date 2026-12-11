#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""turn343.py A.npz B.npz (w343) -- per-assistant-turn read of B vs A on the same documents (rows343 outputs): an assistant turn = a maximal run of consecutive
scored positions; per doc and turn the KL sums; the per-turn log ratio log(B_t / A_t) regressed on the turn index (pooled over docs, weighted by the turn's rows)
-> slope per turn + 90 % document-bootstrap CI; also the whole-panel mean log ratio of the doc sums. Prints one JSON line."""
import json, sys
import numpy as np
A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
docs = sorted({k[1:].split("_")[0] for k in A.files} & {k[1:].split("_")[0] for k in B.files}, key=int)
per = []
for d in docs:
    pa, ka, pb, kb = A[f"d{d}_pos"], A[f"d{d}_kl"].astype(np.float64), B[f"d{d}_pos"], B[f"d{d}_kl"].astype(np.float64)
    assert np.array_equal(pa, pb), d
    if len(pa) == 0: continue
    t = np.concatenate([[0], np.cumsum(np.diff(pa) > 1)])            # turn index per row
    T = int(t.max()) + 1
    sa = np.bincount(t, ka, T); sb = np.bincount(t, kb, T); nr = np.bincount(t, None, T)
    per.append({"doc": int(d), "turns": T, "x": np.arange(T), "lr": np.log(np.maximum(sb, 1e-12) / np.maximum(sa, 1e-12)), "w": nr, "doc_lr": float(np.log(sb.sum() / sa.sum()))})


def slope(P):
    x = np.concatenate([p["x"] for p in P]).astype(float); y = np.concatenate([p["lr"] for p in P]); w = np.concatenate([p["w"] for p in P]).astype(float)
    xm = (w * x).sum() / w.sum(); ym = (w * y).sum() / w.sum()
    return float((w * (x - xm) * (y - ym)).sum() / max((w * (x - xm) ** 2).sum(), 1e-12))


rng = np.random.default_rng(0); bs = [slope([per[i] for i in rng.integers(0, len(per), len(per))]) for _ in range(2000)]
dl = np.array([p["doc_lr"] for p in per]); bm = [dl[rng.integers(0, len(dl), len(dl))].mean() for _ in range(2000)]
print(json.dumps({"docs": len(per), "turns_median": float(np.median([p["turns"] for p in per])), "slope_per_turn": slope(per), "slope_ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
                  "mean_log_ratio": float(dl.mean()), "mlr_ci90": [float(np.percentile(bm, 5)), float(np.percentile(bm, 95))]}))
