#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana343.py PAIRS.json [--out FILE.json] (w343) -- paired per-document comparisons of read dirs (eval-<set>.json of qad323 --eval-only): for each pair
{"name", "a": DIR (reference), "b": DIR, "sets": [...]}: HL ratio B / A of the document KL sums (row-weighted), 90 % document-bootstrap CI, ratio of means,
w323's tail guard, the common-1210 tail rule (doc ratio >= 1.5 AND its mean-KL increase > 0.5 x the pool's median doc mean KL under A), and the mean log
ratio with a 90 % bootstrap CI (LC / LD whole-panel tail read). Missing reads are reported as pending. Box2: robust_paired from w323's code."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "323-break-queue"))
import robust_paired as rp

ap = argparse.ArgumentParser(); ap.add_argument("pairs"); ap.add_argument("--out", default=None)
a = ap.parse_args()


def docs(d, s):
    p = f"{d}/eval-{s}.json"
    if not os.path.exists(p): return None
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0}


def one(A_, B_):
    ks = sorted(set(A_) & set(B_))
    A = np.array([A_[k][0] for k in ks]); B = np.array([B_[k][0] for k in ks]); N = np.array([A_[k][1] for k in ks], float)
    c = rp.compare(A, B, N); fired, g = rp.tail_guard(A, B)
    r = B / A; ma, mb = A / N, B / N; med = float(np.median(ma))
    tail = [(int(k), round(float(x), 3), round(float(y - z), 5)) for k, x, y, z in zip(ks, r, mb, ma) if x >= 1.5 and (y - z) > 0.5 * med]
    lr = np.log(r); rng = np.random.default_rng(0); bs = np.array([lr[rng.integers(0, len(lr), len(lr))].mean() for _ in range(2000)])
    worst = sorted(zip(r, ks, mb - ma), reverse=True)[:5]
    return {"docs": len(ks), "hl": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "kl_a": float(A.sum() / N.sum()), "kl_b": float(B.sum() / N.sum()),
            "better": int((B < A).sum()), "worse": int((B > A).sum()), "guard323": bool(fired), "tail1210": tail,
            "mean_log_ratio": float(lr.mean()), "mlr_ci": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "worst5": [[int(k), round(float(x), 3), round(float(d), 5)] for x, k, d in worst]}


out = []
for p in json.load(open(a.pairs)):
    rec = {"name": p["name"], "a": p["a"], "b": p["b"], "sets": {}}
    for s in p["sets"]:
        A_, B_ = docs(p["a"], s), docs(p["b"], s)
        rec["sets"][s] = "pending" if A_ is None or B_ is None else one(A_, B_)
    out.append(rec)
    for s, v in rec["sets"].items():
        if v == "pending": print(f"{p['name']:40s} {s:6s} pending"); continue
        print(f"{p['name']:40s} {s:6s} HL {v['hl']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] rom {v['rom']:.4f} docs {v['docs']} better/worse {v['better']}/{v['worse']} "
              f"mlr {v['mean_log_ratio']:+.4f} [{v['mlr_ci'][0]:+.4f}, {v['mlr_ci'][1]:+.4f}] tail1210 {len(v['tail1210'])} guard323 {int(v['guard323'])} kl {v['kl_a']:.5f}->{v['kl_b']:.5f}")
if a.out: json.dump(out, open(a.out + ".part", "w"), indent=1); os.replace(a.out + ".part", a.out)
