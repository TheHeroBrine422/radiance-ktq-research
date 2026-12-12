#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""bnoise357.py RUNDIR [--json OUT] [--events LOG] [--go FILE] [--boot 2000] [--long-rows 32768] (w357, INDEX #345, box2 CPU) -- the gradient noise scale of the joint
FTR parameters from qad357 --measure-only (OUT/bn357.*): scales only, the 4 freed weight tensors, and both together, in the raw (SGD) metric and the Adam metric
(gradients / (sqrt(v_hat) + eps), v_hat from the W357 warm-up). Estimator = w350's (bnoise350.est / summarize: row-weighted, |G|^2 from distinct-document pairs,
tr Sigma from leave-one-out, 90 % document bootstrap), on:
  scales   the EXACT per-document gradients (Gram X X^T over the stored fp32 rows; Adam metric: X * inv);
  weights  qad350's count sketches (Gram of sketches, unbiased off the diagonal; the diagonal = the exact |g_d|^2);
  combined Gram and exact squares summed (scales + weights: one parameter vector).
Step check (sketch-free): every step's exact |G_step|^2 (weights: the host accumulators; scales: the step's gradient) vs |G|^2 + tr Sigma_row / R_step (raw metric).

Pre-registered rule (w357 RULES.md §1, the user's): GO (batch fixed at ~12k; the LR grid runs) iff the point estimates of B_noise (positions) of scales-only AND
combined are >= 1,000,000 in BOTH metrics (raw and Adam). Otherwise STOP (report to the lead before the grid). --go FILE is written only on GO."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "350-bnoise-sketch"))
import numpy as np
import bnoise350 as B

THRESH = 1e6


def load(d):
    info = json.load(open(os.path.join(d, "bn357-info.json"))); T, m, st = len(info["keys"]), info["m"], info["s_tot"]
    adam = info.get("adam_from") is not None; per_w = (2 if adam else 1) * T * m
    meta = [json.loads(l) for l in open(os.path.join(d, "bn357.jsonl")) if l.strip()]
    nw = os.path.getsize(os.path.join(d, "bn357-w.f32")) // (4 * per_w); ns = os.path.getsize(os.path.join(d, "bn357-s.f32")) // (4 * st)
    N = min(len(meta), nw, ns); meta = meta[:N]
    Wt = np.fromfile(os.path.join(d, "bn357-w.f32"), dtype=np.float32, count=N * per_w).reshape(N, 2 if adam else 1, T, m)
    S = np.memmap(os.path.join(d, "bn357-s.f32"), dtype=np.float32, mode="r", shape=(N, st))
    inv = np.fromfile(os.path.join(d, "bn357-s-inv.f32"), dtype=np.float32) if adam else None
    return info, meta, Wt, S, inv


def gram_rows(S, inv=None, ch=1 << 16):
    """X X^T over the column chunks of the [N, s_tot] memmap (fp64); with inv: (X * inv)(X * inv)^T. Returns (raw, adam or None)"""
    N, st = S.shape; K = np.zeros((N, N)); Ka = np.zeros((N, N)) if inv is not None else None
    for c in range(0, st, ch):
        X = np.asarray(S[:, c:c + ch], dtype=np.float64); K += X @ X.T
        if inv is not None: X *= inv[c:c + ch].astype(np.float64); Ka += X @ X.T
    return K, Ka


def step_check(d, groups):
    """the trainer's exact step gradients vs the estimate (raw metric); groups: name -> (G2, tr_row, key) with key 'w' (host accumulators), 's' or 'ws'"""
    p = os.path.join(d, "meas347.jsonl")
    if not os.path.exists(p): return None
    st = [json.loads(l) for l in open(p) if l.strip()]; st = [r for r in st if r["kind"] == "step" and r["rows"] > 0]
    R = np.array([r["rows"] for r in st], float); out = {"steps": len(st), "rows_per_step_mean": float(R.mean()) if len(R) else None}
    for nm, (G2, tr, key) in groups.items():
        obs = np.array([(sum(r["G_sq"]) if "w" in key else 0.0) + (r.get("S_sq", 0.0) if "s" in key else 0.0) for r in st])
        pred = G2 + tr / R
        out[nm] = {"obs_mean": float(obs.mean()), "pred_mean": float(pred.mean()), "obs_over_pred": float(obs.mean() / pred.mean())}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--json", default=None); ap.add_argument("--events", default=None)
    ap.add_argument("--go", default=None); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--long-rows", type=float, default=32768)
    x = ap.parse_args(); t0 = time.time()
    info, meta, Wt, S, inv = load(x.run); N = len(meta); adam = inv is not None
    n = np.array([r["rows"] for r in meta], float)
    Kw = [B.grams(np.ascontiguousarray(Wt[:, k])) for k in range(Wt.shape[1])]           # [T, N, N] per metric
    del Wt
    Ks, Ksa = gram_rows(S, inv)
    print(f"{N} documents, {n.sum():.0f} gen rows, Grams in {time.time() - t0:.0f} s", flush=True)
    ew = np.array([r["sq_w"] for r in meta], float).T; es = np.array([r["sq_s"] for r in meta], float)
    # the sketch Gram's diagonal is biased (|s_d|^2 != |g_d|^2): the estimator only reads off-diagonal K (pairs) and the exact e; scales' Gram is exact
    metrics = {"raw": (Ks, Kw[0].sum(0), es, ew.sum(0))}
    if adam:
        ewa = np.array([r["sq_w_adam"] for r in meta], float).T; esa = np.array([r["sq_s_adam"] for r in meta], float)
        metrics["adam"] = (Ksa, Kw[1].sum(0), esa, ewa.sum(0))
    res = {"run": x.run, "docs": N, "rows": float(n.sum()), "max_step": max(r["steps"][1] for r in meta), "adam_from": info.get("adam_from"),
           "s_tot": info["s_tot"], "scale_vectors": len(info["scales"]), "keys": info["keys"], "m": info["m"], "rule": {"threshold_positions": THRESH}}
    keep = n <= x.long_rows
    for mt, (KS, KW, eS, eW) in metrics.items():
        R = {}
        for g, (K, e) in {"scales": (KS, eS), "weights": (KW, eW), "combined": (KS + KW, eS + eW)}.items():
            R[g] = B.summarize(K, e, n, x.boot)
            R[g]["short"] = B.summarize(K[np.ix_(keep, keep)], e[keep], n[keep], max(200, x.boot // 4))
            R[g]["top_docs"] = B.top_docs(K, e, n, meta, 6)
        if mt == "raw":
            R["weights_per_tensor"] = [B.summarize(Kw[0][t], ew[t], n, max(200, x.boot // 4)) for t in range(len(info["keys"]))]
            R["step_check"] = step_check(x.run, {"scales": (R["scales"]["G2"], R["scales"]["trSigma_row"], "s"), "weights": (R["weights"]["G2"], R["weights"]["trSigma_row"], "w"),
                                                 "combined": (R["combined"]["G2"], R["combined"]["trSigma_row"], "ws")})
        res[mt] = R
    res["sketch_check"] = B.sketch_check([dict(r, sq=r["sq_w"], sk_sq=r["sk_sq_w"]) for r in meta], len(info["keys"]))
    our = (res["raw"]["step_check"] or {}).get("rows_per_step_mean") or float("nan"); res["our_batch_positions"] = our
    vals = {f"{g}/{mt}": res[mt][g]["B_pos"] for mt in metrics for g in ("scales", "combined")}
    go = adam and all(v >= THRESH for v in vals.values())
    res["rule"].update({"values": vals, "go": bool(go), "why": "all four >= 1M" if go else ("no Adam metric (warm-up state missing)" if not adam else
                        "below 1M: " + ", ".join(f"{k} {v:.3g}" for k, v in vals.items() if not v >= THRESH))})
    for mt in metrics:
        for g in ("scales", "weights", "combined"):
            A = res[mt][g]; c = A["ci90"]
            print(f"{mt:4s} {g:8s}: B_noise {A['B_pos']:.4g} positions [{c['B_pos'][0]:.4g}, {c['B_pos'][1]:.4g}] = {A['B_docs']:.1f} docs; |G|^2 {A['G2']:.4g} "
                  f"[{c['G2'][0]:.4g}, {c['G2'][1]:.4g}] (draws <= 0: {A['boot_G2_nonpositive']}); tr Sigma_row {A['trSigma_row']:.4g}; SNR at our {our:.0f}-row step "
                  f"{our * A['snr_per_pos']:.4f}; top 1 % docs {A['h2_top1pct_share']:.0%}; without docs > {x.long_rows:.0f} rows B {A['short']['B_pos']:.4g}")
    print("RULE:", "GO" if go else "STOP", res["rule"]["why"])
    if x.json:
        os.makedirs(os.path.dirname(os.path.abspath(x.json)), exist_ok=True)
        json.dump(res, open(x.json + ".part", "w"), indent=1); os.replace(x.json + ".part", x.json)
    if x.events:
        os.environ["TZ"] = "America/Chicago"; time.tzset()
        f = lambda mt, g: f"{res[mt][g]['B_pos']:.3g} [{res[mt][g]['ci90']['B_pos'][0]:.3g}, {res[mt][g]['ci90']['B_pos'][1]:.3g}]"
        line = (f"BNOISE357 ({N} docs, {n.sum() / 1e6:.2f}M rows, {our:.0f} rows / step): " + "; ".join(f"{mt}: scales {f(mt, 'scales')}, weights {f(mt, 'weights')}, "
                f"combined {f(mt, 'combined')}" for mt in metrics) + f" -> RULE {'GO (batch ~12k, grid runs)' if go else 'STOP for the lead: ' + res['rule']['why']}")
        with open(x.events, "a") as fh: fh.write(time.strftime("%m-%d %I:%M %p %Z") + " " + line + "\n")
    if x.go and go: open(x.go, "w").write(json.dumps(res["rule"]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
