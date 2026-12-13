#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana364.py READS_DIR BASE_DIR OUT.json [--ids D01,D02,..] (w364, INDEX #354) -- per mix X of design364.json with a finished read READS_DIR/w364-X/eval-<set>.json: the response of the price model,
y = log(sum KL_mix / sum KL_shipped) over the common scored documents (rom, row-weighted ratio of means) with a paired 2,000-resample document-bootstrap SE, the log HL ratio (robust_paired) with its
90 % CI, and the common-1210 tail list (doc ratio >= 1.5 AND absolute mean-KL increase > 0.5 x the pool's median doc mean KL). Sets f2cxA (every mix) and f2xcA (the held-out H*). BASE_DIR = the shipped
2.50 reads (/data/q27/w343/reads/base2.50). Run on box2 (reads) or on copies of the eval jsons; writes OUT.json atomically."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "313-f2s-allocation"))
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import robust_paired as rp

ap = argparse.ArgumentParser(); ap.add_argument("reads"); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--ids", default=None); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()


def docs(d, s):
    p = f"{d}/eval-{s}.json"
    if not os.path.exists(p): return None
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0}


def one(A_, B_):
    ks = sorted(set(A_) & set(B_)); A = np.array([A_[k][0] for k in ks]); B = np.array([B_[k][0] for k in ks]); N = np.array([A_[k][1] for k in ks], float)
    y = float(np.log(B.sum() / A.sum())); rng = np.random.default_rng(364); n = len(ks)
    bs = np.empty(a.boot)
    for t in range(a.boot):
        ix = rng.integers(0, n, n); bs[t] = np.log(B[ix].sum() / A[ix].sum())
    c = rp.compare(A, B, N); ma, mb = A / N, B / N; med = float(np.median(ma)); r = B / A
    tail = [[int(k), round(float(x), 3), round(float(p - q), 5)] for k, x, p, q in zip(ks, r, mb, ma) if x >= 1.5 and (p - q) > 0.5 * med]
    return {"docs": n, "y": y, "se": float(bs.std(ddof=1)), "y_ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "hl": float(np.log(c["ratio"])), "hl_ci90": [float(np.log(c["ci"][0])), float(np.log(c["ci"][1]))],
            "kl_ship": float(A.sum() / N.sum()), "kl_mix": float(B.sum() / N.sum()), "tail1210": tail, "better": int((B < A).sum()), "worse": int((B > A).sum())}


def joint(set_, ids):
    """the joint document-bootstrap covariance of the responses y_m (m in ids with a read of `set_`): one resample of the common documents for the shipped read and every mix, so the shared
    document noise (heavy-tailed documents move every mix the same way) is a correlation, not independent noise"""
    Ad = docs(a.base, set_); Bd = {x: docs(f"{a.reads}/w364-{x}", set_) for x in ids}; ids = [x for x in ids if Bd[x] is not None]
    if not ids or Ad is None: return None
    ks = sorted(set(Ad).intersection(*[set(Bd[x]) for x in ids])); A = np.array([Ad[k][0] for k in ks])
    B = np.array([[Bd[x][k][0] for k in ks] for x in ids]); rng = np.random.default_rng(3641); n = len(ks); ys = np.empty((a.boot, len(ids)))
    for t in range(a.boot):
        ix = rng.integers(0, n, n); ys[t] = np.log(B[:, ix].sum(1) / A[ix].sum())
    return {"ids": ids, "docs": n, "y": np.log(B.sum(1) / A.sum()).tolist(), "cov": np.cov(ys.T).tolist()}


ids = a.ids.split(",") if a.ids else sorted(d[len("w364-"):] for d in os.listdir(a.reads) if d.startswith("w364-"))
out = {}
for x in ids:
    rec = {}
    for s in ("f2cxA", "f2xcA"):
        A_, B_ = docs(a.base, s), docs(f"{a.reads}/w364-{x}", s)
        if A_ is not None and B_ is not None: rec[s] = one(A_, B_)
    if rec: out[x] = rec
out["_joint"] = {s_: joint(s_, [x for x in ids if x in out and s_ in out[x]]) for s_ in ("f2cxA", "f2xcA")}
json.dump(out, open(a.out + ".part", "w"), indent=1); os.replace(a.out + ".part", a.out)
for x, r in ((k, v) for k, v in out.items() if k != '_joint'):
    print(x, " ".join(f"{s} y {v['y']:+.4f} se {v['se']:.4f} hl {v['hl']:+.4f} kl {v['kl_ship']:.4f}->{v['kl_mix']:.4f} tail {len(v['tail1210'])}" for s, v in r.items()))
