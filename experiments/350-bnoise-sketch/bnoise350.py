#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""bnoise350.py LABEL=RUNDIR [...] [--json OUT] [--log SCREENS_LOG] [--max-step S] [--boot 2000] (w350, INDEX #338) -- the gradient noise scale
(McCandlish et al. 2018, B_simple = tr(Sigma) / |G|^2) of the FTR testbed's freed tensors from qad350's per-document sketches (OUT/sk350.*).

Data per document d (N documents): g_d = its KL-sum gradient, n_d = its gen rows, e_d = |g_d|^2 exact; K_ab = <s_a, s_b> (sketch Gram, unbiased for <g_a, g_b>).
Primary ("rw", row-weighted = the trainer's step gradient sum(g) / sum(n)):
  G   = E[g] / E[n] (the per-row mean gradient);  |G|^2 = sum_{a != b} K_ab / sum_{a != b} n_a n_b  (distinct-document pairs only: no noise bias)
  h_d = g_d - n_d G;  E|h|^2 = mean_d (e_d - 2 n_d <g_d, G>_loo + n_d^2 |G|^2),  <g_d, G>_loo = sum_{b != d} K_db / sum_{b != d} n_b
  a batch of k documents (R = k nbar rows) has E|G_hat - G|^2 = E|h|^2 / (k nbar^2) = tr Sigma_row / R with tr Sigma_row = E|h|^2 / nbar
  -> B_noise = tr Sigma_row / |G|^2 positions (= / nbar documents); SNR at a batch of R positions = R / B_noise; SNR = 1 at R = B_noise.
Secondary ("doc", w347's document unit: per-document mean gradient u_d = g_d / n_d, documents weighted equally):
  |G_u|^2 = mean_{a != b} K_ab / (n_a n_b), tr Sigma_u = mean e_d / n_d^2 - |G_u|^2, B = tr Sigma_u / |G_u|^2 documents (x nbar positions).
Per freed tensor and for all 4 together (Gram and e summed). 90 % CI: bootstrap over documents (multinomial counts c; pairs of copies of the same document
excluded, the leave-one-out leaves out every copy). Sketch check: the in-run consecutive-document pairs (exact <g_d, g_prev> vs the sketch's), error / (|g_a||g_b|).
Consistency check (sketch-free): the trainer's exact step |G_step|^2 (meas347 `step` records) vs the prediction |G|^2 (1 + B_noise / R_step)."""
import argparse, json, os, time
import numpy as np


def load(d, max_step=None):
    info = json.load(open(os.path.join(d, "sk350-info.json"))); m = info["m"]; T = len(info["keys"])
    meta = [json.loads(l) for l in open(os.path.join(d, "sk350.jsonl")) if l.strip()]
    S = np.fromfile(os.path.join(d, "sk350.f32"), dtype=np.float32)
    n_full = S.size // (T * m); meta = meta[:n_full]
    S = S[:len(meta) * T * m].reshape(len(meta), T, m)
    if max_step is not None:
        keep = [k for k, r in enumerate(meta) if r["steps"][1] <= max_step]; meta = [meta[k] for k in keep]; S = S[keep]
    return info, meta, S


def grams(S):
    """per-tensor fp64 Gram matrices [T, N, N] (chunked over the sketch width)"""
    N, T, m = S.shape; K = np.zeros((T, N, N))
    for t in range(T):
        for c in range(0, m, 16384):
            X = S[:, t, c:c + 16384].astype(np.float64); K[t] += X @ X.T
    return K


def est(K, e, n, c=None):
    """estimates from Gram K [N, N], exact e [N], rows n [N], document weights c (bootstrap counts; None = 1)"""
    if c is None: c = np.ones(len(n))
    dK = np.diag(K); Kc = K @ c; nc = float(n @ c)
    pair_K = float(c @ Kc - (c * c) @ dK); pair_n = nc * nc - float((c * c) @ (n * n))
    G2 = pair_K / pair_n
    loo = (Kc - c * dK) / (nc - c * n)                     # <g_d, G> leaving out every copy of d
    C = c.sum(); nbar = nc / C
    h2 = float(c @ (e - 2 * n * loo + n * n * G2)) / C
    tr_row = h2 / nbar
    # w347's document unit
    Ku = K / np.outer(n, n); dKu = np.diag(Ku); Kuc = Ku @ c
    Gu2 = float(c @ Kuc - (c * c) @ dKu) / (C * C - float(c @ c))
    tru = float(c @ (e / n ** 2)) / C - Gu2
    return {"G2": G2, "trSigma_row": tr_row, "h2": h2, "nbar": nbar, "B_pos": tr_row / G2 if G2 > 0 else float("nan"),
            "doc_G2": Gu2, "doc_trSigma": tru, "doc_B_docs": tru / Gu2 if Gu2 > 0 else float("nan")}


def summarize(K, e, n, boot, seed=0):
    p = est(K, e, n); rng = np.random.default_rng(seed); N = len(n)
    B = [est(K, e, n, rng.multinomial(N, np.full(N, 1.0 / N)).astype(float)) for _ in range(boot)]
    q = lambda k: [float(np.nanquantile([b[k] for b in B], 0.05)), float(np.nanquantile([b[k] for b in B], 0.95))]
    neg = lambda k: int(sum(1 for b in B if not b[k] > 0))
    p["ci90"] = {k: q(k) for k in ("G2", "trSigma_row", "B_pos", "doc_G2", "doc_B_docs")}
    p["boot_G2_nonpositive"] = neg("G2"); p["boot_doc_G2_nonpositive"] = neg("doc_G2"); p["boot"] = boot
    p["B_docs"] = p["B_pos"] / p["nbar"]; p["doc_B_pos"] = p["doc_B_docs"] * p["nbar"]
    p["ci90"]["doc_B_pos"] = [x * p["nbar"] for x in p["ci90"]["doc_B_docs"]]
    return p


def sketch_check(meta, T):
    rel = [[] for _ in range(T)]; srel = [[] for _ in range(T)]
    by = {r["n"]: r for r in meta}
    for r in meta:
        for t in range(T):
            if r["sq"][t] > 0: srel[t].append(r["sk_sq"][t] / r["sq"][t] - 1)
        if "chk" not in r or r["chk"]["prev_n"] not in by: continue
        pr = by[r["chk"]["prev_n"]]
        for t in range(T):
            z = (r["sq"][t] * pr["sq"][t]) ** 0.5
            if z > 0: rel[t].append((r["chk"]["sk_dot"][t] - r["chk"]["dot"][t]) / z)
    f = lambda v: {"n": len(v), "rms": float(np.sqrt(np.mean(np.square(v)))) if v else None, "max_abs": float(np.max(np.abs(v))) if v else None}
    return {"pair_err_over_norms": [f(v) for v in rel], "self_sq_rel_err": [f(v) for v in srel]}


def step_check(d, G2, B_pos, max_step=None):
    p = os.path.join(d, "meas347.jsonl")
    if not os.path.exists(p): return None
    st = [json.loads(l) for l in open(p) if l.strip()]
    st = [r for r in st if r["kind"] == "step" and r["rows"] > 0 and (max_step is None or r["step"] <= max_step)]
    obs = np.array([sum(r["G_sq"]) for r in st]); R = np.array([r["rows"] for r in st], float)
    pred = G2 * (1 + B_pos / R)
    return {"steps": len(st), "rows_per_step_mean": float(R.mean()), "obs_mean_Gstep_sq": float(obs.mean()), "pred_mean_Gstep_sq": float(pred.mean()),
            "obs_over_pred": float(obs.mean() / pred.mean())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--json", default=None); ap.add_argument("--log", default=None)
    ap.add_argument("--max-step", type=int, default=None); ap.add_argument("--boot", type=int, default=2000)
    x = ap.parse_args(); res = {}; line = []
    for spec in x.runs:
        lab, _, d = spec.partition("=")
        info, meta, S = load(d, x.max_step); T = len(info["keys"]); t0 = time.time()
        Kt = grams(S); del S
        n = np.array([r["rows"] for r in meta], float); et = np.array([r["sq"] for r in meta], float).T
        R = {"docs": len(meta), "rows": float(n.sum()), "max_step": max(r["steps"][1] for r in meta), "keys": info["keys"], "m": info["m"]}
        R["all"] = summarize(Kt.sum(0), et.sum(0), n, x.boot)
        R["per_tensor"] = [summarize(Kt[t], et[t], n, max(200, x.boot // 4)) for t in range(T)]
        R["sketch_check"] = sketch_check(meta, T); R["step_check"] = step_check(d, R["all"]["G2"], R["all"]["B_pos"], x.max_step)
        sc = R["step_check"]; our = sc["rows_per_step_mean"] if sc else float("nan"); R["our_batch_positions"] = our
        A = R["all"]; R["snr_at_our_batch"] = our / A["B_pos"]; R["snr_at_our_batch_ci90"] = [our / A["ci90"]["B_pos"][1], our / A["ci90"]["B_pos"][0]]
        res[lab] = R
        print(f"{lab}: {R['docs']} documents, {R['rows']:.0f} gen rows (to step {R['max_step']}), nbar {A['nbar']:.0f} rows; Gram + {x.boot} bootstraps in {time.time() - t0:.0f} s")
        print(f"  rw: |G|^2 {A['G2']:.4g} [{A['ci90']['G2'][0]:.4g}, {A['ci90']['G2'][1]:.4g}] (bootstraps <= 0: {A['boot_G2_nonpositive']}), tr Sigma_row {A['trSigma_row']:.4g}, "
              f"B_noise {A['B_pos']:.0f} positions [{A['ci90']['B_pos'][0]:.0f}, {A['ci90']['B_pos'][1]:.0f}] = {A['B_docs']:.1f} docs; "
              f"SNR at our batch ({our:.0f} positions) {R['snr_at_our_batch']:.3f} [{R['snr_at_our_batch_ci90'][0]:.3f}, {R['snr_at_our_batch_ci90'][1]:.3f}]")
        print(f"  doc unit (w347's, docs equal): B {A['doc_B_docs']:.1f} docs [{A['ci90']['doc_B_docs'][0]:.1f}, {A['ci90']['doc_B_docs'][1]:.1f}] = "
              f"{A['doc_B_pos']:.0f} positions [{A['ci90']['doc_B_pos'][0]:.0f}, {A['ci90']['doc_B_pos'][1]:.0f}] (bootstraps |G|^2 <= 0: {A['boot_doc_G2_nonpositive']})")
        for t, P in enumerate(R["per_tensor"]):
            print(f"  {info['keys'][t].split('layers.')[-1]}: B_noise {P['B_pos']:.0f} positions [{P['ci90']['B_pos'][0]:.0f}, {P['ci90']['B_pos'][1]:.0f}], |G|^2 {P['G2']:.3g}, "
                  f"tr Sigma_row {P['trSigma_row']:.3g} (bootstraps |G|^2 <= 0: {P['boot_G2_nonpositive']})")
        print("  sketch check (pair error / (|g_a||g_b|), rms / max): " + ", ".join(f"{c['rms']:.2e} / {c['max_abs']:.2e}" for c in R["sketch_check"]["pair_err_over_norms"] if c["n"]))
        if sc: print(f"  step check: mean exact |G_step|^2 {sc['obs_mean_Gstep_sq']:.4g} vs predicted {sc['pred_mean_Gstep_sq']:.4g} (ratio {sc['obs_over_pred']:.3f}) over {sc['steps']} steps")
        line.append(f"{lab}: B_noise {A['B_pos']:.0f} positions [{A['ci90']['B_pos'][0]:.0f}, {A['ci90']['B_pos'][1]:.0f}] ({A['B_docs']:.1f} docs, {R['docs']} docs to step "
                    f"{R['max_step']}), SNR at our batch {our:.0f} = {R['snr_at_our_batch']:.2f}; per tensor "
                    + ", ".join(f"{P['B_pos']:.0f}" for P in R["per_tensor"]) + f"; doc-unit {A['doc_B_pos']:.0f} [{A['ci90']['doc_B_pos'][0]:.0f}, {A['ci90']['doc_B_pos'][1]:.0f}]")
    if x.json:
        os.makedirs(os.path.dirname(os.path.abspath(x.json)), exist_ok=True)
        json.dump(res, open(x.json + ".part", "w"), indent=1); os.replace(x.json + ".part", x.json)
    if x.log and line:
        os.environ["TZ"] = "America/Chicago"; time.tzset(); ts = time.strftime("%m-%d %I:%M %p %Z")
        with open(x.log, "a") as f: f.write(f"{ts} BNOISE-SKETCH " + "; ".join(line) + "\n")


if __name__ == "__main__":
    main()
