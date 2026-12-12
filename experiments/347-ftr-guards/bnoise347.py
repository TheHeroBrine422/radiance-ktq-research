#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""bnoise347.py LABEL=RUNDIR [LABEL=RUNDIR ...] [--json OUT] [--log SCREENS_LOG] (w347, INDEX #335) -- the gradient noise scale (McCandlish et al. 2018,
B_simple = tr(Sigma) / |G|^2) of the FTR testbed's freed tensors from qad347 --measure-only runs (OUT/meas347.jsonl).

Two-batch-size estimator with b = one unit and B = the batch's units, per batch:
  |G|^2  ~ (B |G_B|^2 - |g_b|^2) / (B - 1)          tr Sigma ~ (|g_b|^2 - |G_B|^2) / (1 - 1 / B)
|g_b|^2 = the mean over the batch's units of a unit's squared gradient norm (per-row-mean gradient), |G_B|^2 = the batch's (row-weighted) mean gradient.
B_noise (units) = mean_batches(tr Sigma) / mean_batches(|G|^2); 90 % CI by bootstrap over batches (2,000). In positions: x the mean gen rows per unit.
Variant `eff`: B replaced by B_eff = 1 / sum(w_u^2), w_u = rows_u / rows (the batch mean is row-weighted; equal per-unit covariance assumed).
Units: `window` = one training segment (an 8k window or one short document; batch = the step), `doc` = one document (an item's windows summed over steps at the
fixed weights; batch = consecutive completed documents grouped to >= one step's mean gen rows). Batches with B < 2 are skipped (e.g. the 108k-row deep trace,
a group of its own). Our batch = mean gen rows per step of the run."""
import argparse, json, os, time
import numpy as np


def estimate(batches, rng_seed=0, n_boot=2000):
    """batches: list of (sq_units [B], G_sq, rows_units [B]); returns dict with B_noise (units), CI, positions, and the eff variant"""
    rows_all = np.concatenate([np.asarray(r, float) for _, _, r in batches]) if batches else np.zeros(0)
    G2 = []; S = []; G2e = []; Se = []
    for sq, GB, rows in batches:
        sq = np.asarray(sq, float); B = len(sq)
        if B < 2: continue
        gb = sq.mean(); w = np.asarray(rows, float) / np.sum(rows); Be = 1.0 / np.sum(w ** 2)
        G2.append((B * GB - gb) / (B - 1)); S.append((gb - GB) / (1 - 1 / B))
        G2e.append((Be * GB - gb) / (Be - 1) if Be > 1 else np.nan); Se.append((gb - GB) / (1 - 1 / Be) if Be > 1 else np.nan)
    G2, S, G2e, Se = map(np.array, (G2, S, G2e, Se)); n = len(G2)
    if n == 0: return {"batches": 0}
    rng = np.random.default_rng(rng_seed); mpu = float(rows_all.mean())

    def ratio(s, g, idx): return float(np.nanmean(s[idx]) / np.nanmean(g[idx]))
    est = ratio(S, G2, np.arange(n)); bs = np.array([ratio(S, G2, rng.integers(0, n, n)) for _ in range(n_boot)])
    est_e = ratio(Se, G2e, np.arange(n)); bse = np.array([ratio(Se, G2e, rng.integers(0, n, n)) for _ in range(n_boot)])
    q = lambda b: [float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))]
    return {"batches": n, "units_per_batch": float(np.mean([len(x[0]) for x in batches if len(x[0]) >= 2])), "rows_per_unit_mean": mpu,
            "rows_per_batch_mean": float(np.mean([np.sum(x[2]) for x in batches if len(x[0]) >= 2])),
            "G_sq_mean": float(np.mean(G2)), "trSigma_mean": float(np.mean(S)), "G_sq_negative_batches": int((G2 < 0).sum()),
            "B_noise_units": est, "B_noise_units_ci90": q(bs), "B_noise_positions": est * mpu, "B_noise_positions_ci90": [x * mpu for x in q(bs)],
            "eff": {"B_noise_units": est_e, "ci90": q(bse), "positions": est_e * mpu, "positions_ci90": [x * mpu for x in q(bse)]}}


def batches_of(recs, kind, tensor=None):
    """(sq_units, G_sq, rows_units) per batch from meas347.jsonl records; tensor = index or None (the sum over the 4 tensors)"""
    pick = (lambda v: float(sum(v))) if tensor is None else (lambda v: float(v[tensor]))
    out = []
    for r in recs:
        if kind == "window" and r["kind"] == "step":
            u = [x for x in r["segs"] if x["rows"] > 0]
            out.append(([pick(x["sq"]) for x in u], pick(r["G_sq"]), [x["rows"] for x in u]))
        if kind == "doc" and r["kind"] == "group":
            out.append(([pick(x["sq"]) for x in r["docs"]], pick(r["G_sq"]), [x["rows"] for x in r["docs"]]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--json", default=None); ap.add_argument("--log", default=None)
    x = ap.parse_args(); res = {}; line = []
    for spec in x.runs:
        lab, _, d = spec.partition("=")
        recs = [json.loads(l) for l in open(os.path.join(d, "meas347.jsonl")) if l.strip()]
        steps = [r for r in recs if r["kind"] == "step"]
        R = {"steps": len(steps), "our_batch_rows_per_step": float(np.mean([r["rows"] for r in steps])) if steps else None,
             "our_batch_units_per_step": float(np.mean([sum(1 for s in r["segs"] if s["rows"] > 0) for r in steps])) if steps else None}
        for kind in ("doc", "window"):
            R[kind] = estimate(batches_of(recs, kind)); R[kind]["per_tensor"] = [estimate(batches_of(recs, kind, t))["B_noise_positions"] if batches_of(recs, kind, t) else None for t in range(4)]
        res[lab] = R
        for kind in ("doc", "window"):
            e = R[kind]
            if e.get("batches"):
                print(f"{lab} {kind}: B_noise {e['B_noise_units']:.1f} units [{e['B_noise_units_ci90'][0]:.1f}, {e['B_noise_units_ci90'][1]:.1f}] = "
                      f"{e['B_noise_positions']:.0f} positions [{e['B_noise_positions_ci90'][0]:.0f}, {e['B_noise_positions_ci90'][1]:.0f}] over {e['batches']} batches "
                      f"({e['units_per_batch']:.1f} units, {e['rows_per_batch_mean']:.0f} rows a batch; {e['G_sq_negative_batches']} with |G|^2 < 0); eff variant "
                      f"{e['eff']['positions']:.0f} [{e['eff']['positions_ci90'][0]:.0f}, {e['eff']['positions_ci90'][1]:.0f}]; per tensor (positions) "
                      + ", ".join("n/a" if v is None else f"{v:.0f}" for v in e["per_tensor"]))
        d_, w_ = R["doc"], R["window"]
        if d_.get("batches") and w_.get("batches"):
            line.append(f"{lab}: doc {d_['B_noise_positions']:.0f} positions [{d_['B_noise_positions_ci90'][0]:.0f}, {d_['B_noise_positions_ci90'][1]:.0f}] "
                        f"({d_['B_noise_units']:.1f} docs), window {w_['B_noise_positions']:.0f} [{w_['B_noise_positions_ci90'][0]:.0f}, {w_['B_noise_positions_ci90'][1]:.0f}]")
        print(f"{lab}: our batch {R['our_batch_rows_per_step']:.0f} gen rows / step, {R['our_batch_units_per_step']:.1f} windows / step")
    if x.json: json.dump(res, open(x.json, "w"), indent=1)
    if x.log and line:
        our = np.mean([r["our_batch_rows_per_step"] for r in res.values() if r["our_batch_rows_per_step"]])
        os.environ["TZ"] = "America/Chicago"; time.tzset(); ts = time.strftime("%m-%d %I:%M %p %Z")
        with open(x.log, "a") as f: f.write(f"{ts} BNOISE " + "; ".join(line) + f"; our batch {our:.0f} positions / step\n")


if __name__ == "__main__":
    main()
