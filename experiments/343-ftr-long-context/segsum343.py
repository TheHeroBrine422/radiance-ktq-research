#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""segsum343.py (w343) -- summary of seg343.sh: (1) the 40-doc check (python read, shipped 2.50, Q 1024 vs Q 16384 = one segment a doc): paired HL ratio + CI, docs
moving > 1 %; (2) doc 464 / 511 per-row KL difference Q1024 - Q16384 by offset inside the 1,024-token segment and by segment; diag.json's layer / state diffs
(first layer with a difference, by layer type); (3) radiance --kld-ref (served, full context) per-doc scored KL sums vs the python Q1024 / Q16384 sums on the 42 docs.
Writes /data/q27/w343/seg343.json; prints the tables."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import robust_paired as rp
W = "/data/q27/w343"; out = {}


def rd(p):
    return {d["i"]: (d["kl_sum"], d["rows"]) for d in json.load(open(p))["docs"] if d["rows"] > 0} if os.path.exists(p) else None


a, b = rd(f"{W}/reads/seg40-q1024/eval-calibQ.json"), rd(f"{W}/reads/seg40-q16384/eval-calibQ.json")
if a and b:
    ks = sorted(set(a) & set(b)); A = np.array([a[k][0] for k in ks]); B = np.array([b[k][0] for k in ks]); N = np.array([a[k][1] for k in ks], float)
    c = rp.compare(A, B, N); r = B / A
    out["seg40"] = {"docs": len(ks), "hl_q16k_over_q1k": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "kl_q1k": float(A.sum() / N.sum()), "kl_q16k": float(B.sum() / N.sum()),
                    "n_lower_q16k": int((B < A).sum()), "n_higher_q16k": int((B > A).sum()), "n_equal": int((B == A).sum()),
                    "moving_gt_1pct": sorted([[int(k), round(float(x), 4)] for k, x in zip(ks, r) if abs(x - 1) > 0.01], key=lambda t: t[1])}
    print(f"40-doc check: HL(Q16k / Q1k) {c['ratio']:.4f} [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}], ratio of means {c['ratio_of_means']:.4f}; KL/row {A.sum() / N.sum():.5f} -> {B.sum() / N.sum():.5f}; "
          f"lower / higher / equal at Q16k {out['seg40']['n_lower_q16k']} / {out['seg40']['n_higher_q16k']} / {out['seg40']['n_equal']}; docs moving > 1 %: {out['seg40']['moving_gt_1pct']}")
else: print("40-doc check: pending")
bands = [(0, 4), (4, 16), (16, 64), (64, 256), (256, 1024)]
out["perrow"] = {}
for i in (464, 511):
    p1, p2 = f"{W}/diag/rows-{i}-q1024.npy", f"{W}/diag/rows-{i}-q16384.npy"
    if not (os.path.exists(p1) and os.path.exists(p2)): continue
    x, y = np.load(p1), np.load(p2); assert np.array_equal(x[:, 0], y[:, 0]); pos = x[:, 0].astype(int); d = x[:, 1] - y[:, 1]; off = pos % 1024; seg = pos // 1024
    rec = {"sum_diff": float(d.sum()), "abs_by_offset": {f"{u}-{v}": [float(np.abs(d[(off >= u) & (off < v)]).mean()) if ((off >= u) & (off < v)).any() else None, int(((off >= u) & (off < v)).sum())] for u, v in bands},
           "sum_by_segment": [round(float(d[seg == s].sum()), 4) for s in range(seg.max() + 1)], "first_pos_absdiff_gt_1e-3": int(pos[np.argmax(np.abs(d) > 1e-3)]) if (np.abs(d) > 1e-3).any() else None,
           "top10_pos": [[int(p_), round(float(v_), 4)] for p_, v_ in sorted(zip(pos, d), key=lambda t: -abs(t[1]))[:10]]}
    out["perrow"][i] = rec
    print(f"doc {i}: sum(Q1k - Q16k) {d.sum():.4f}; mean |diff| by offset in the 1k segment {rec['abs_by_offset']}; by segment {rec['sum_by_segment']}; first |diff| > 1e-3 at {rec['first_pos_absdiff_gt_1e-3']}; top {rec['top10_pos'][:5]}")
if os.path.exists(f"{W}/diag/diag.json"):
    dg = json.load(open(f"{W}/diag/diag.json")); L = dg["layers"]
    first = next((e for e in L if any(v > 1e-3 for v in e["out_maxdiff_by_offset"].values())), None)
    out["diag"] = {"first_layer_out_diff": first, "final_h": dg.get("final_h_maxdiff_by_offset"),
                   "state_maxdiff": [{k: e.get(k) for k in ("layer", "type", "rec_maxdiff", "rec_maxabs", "rec_dtype", "conv_maxdiff", "conv_dtype", "kv_maxdiff", "kv_len", "out_maxdiff_by_offset", "out_first_half_seg_maxdiff")} for e in L]}
    print("diag: first layer whose output differs (rel > 1e-3) on positions 1024..2047:", json.dumps(first))
    print("diag: final hidden max |diff| by offset:", dg.get("final_h_maxdiff_by_offset"))
    for e in L[:8]: print("  layer", e["layer"], e["type"], {k: e.get(k) for k in ("rec_maxdiff", "rec_maxabs", "conv_maxdiff", "kv_maxdiff", "kv_len", "out_first_half_seg_maxdiff")}, e["out_maxdiff_by_offset"])
G = f"{W}/gold/seg42"; R = f"{W}/rad/seg42.json.rows"
if os.path.exists(R) and os.path.exists(f"{G}/kld.json"):
    m = json.load(open(f"{G}/kld.json")); ids = json.load(open(f"{W}/in/segchk42-docs.json")); gen = np.fromfile(f"{G}/gen.u8", np.uint8)
    kl = np.fromfile(R, np.float32).reshape(-1, 4)[:, 0].astype(np.float64); assert len(kl) == m["rows"] == len(gen), (len(kl), m["rows"], len(gen))
    o = 0; radd = {}
    for k, d in enumerate(m["docs"]):
        n = d["tokens"] - 1 - d["score_from"]; g = gen[o:o + n].astype(bool); radd[ids[k]] = (float(kl[o:o + n][g].sum()), int(g.sum())); o += n
    q1 = dict(a or {}); q16 = dict(b or {})
    for i in (464, 511):
        for q, dd in ((1024, q1), (16384, q16)):
            p_ = f"{W}/diag/rows-{i}-q{q}.npy"
            if os.path.exists(p_): z = np.load(p_); dd[i] = (float(z[:, 1].sum()), len(z))
    ks = [k for k in ids if k in q1 and k in q16 and k in radd]
    rows = [[k, radd[k][1], q1[k][1], round(radd[k][0], 4), round(q1[k][0], 4), round(q16[k][0], 4)] for k in ks]
    Rr = np.array([radd[k][0] for k in ks]); P1 = np.array([q1[k][0] for k in ks]); P16 = np.array([q16[k][0] for k in ks])
    out["radiance"] = {"docs": rows, "sum_rad": float(Rr.sum()), "sum_q1k": float(P1.sum()), "sum_q16k": float(P16.sum()),
                       "median_abs_log_q1k_vs_rad": float(np.median(np.abs(np.log(P1 / Rr)))), "median_abs_log_q16k_vs_rad": float(np.median(np.abs(np.log(P16 / Rr)))),
                       "n_q16k_closer": int((np.abs(np.log(P16 / Rr)) < np.abs(np.log(P1 / Rr))).sum()), "n": len(ks)}
    print(f"radiance vs python on {len(ks)} docs: KL sums rad {Rr.sum():.3f}, py Q1k {P1.sum():.3f}, py Q16k {P16.sum():.3f}; median |log py/rad| Q1k {out['radiance']['median_abs_log_q1k_vs_rad']:.4f}, "
          f"Q16k {out['radiance']['median_abs_log_q16k_vs_rad']:.4f}; Q16k closer on {out['radiance']['n_q16k_closer']} / {len(ks)}")
    print("  doc 464:", [r_ for r_ in rows if r_[0] == 464], " doc 511:", [r_ for r_ in rows if r_[0] == 511], " (doc, rad rows, py rows, rad, py Q1k, py Q16k)")
else: print("radiance: pending")
json.dump(out, open(f"{W}/seg343.json", "w"), indent=1)
