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
  |G|^2 <= 0 (in the point estimate or a bootstrap draw) -> B_noise = inf (the CI's upper end is then unbounded); snr_per_pos = |G|^2 / tr Sigma_row is the
  well-behaved form. h2_top1pct_share = the share of mean |h_d|^2 from the top 1 % of documents (heavy-tail diagnostic).
Secondary ("doc", w347's document unit: per-document mean gradient u_d = g_d / n_d, documents weighted equally):
  |G_u|^2 = mean_{a != b} K_ab / (n_a n_b), tr Sigma_u = mean e_d / n_d^2 - |G_u|^2, B = tr Sigma_u / |G_u|^2 documents (x nbar positions).
Per freed tensor and for all 4 together (Gram and e summed). Sensitivity "short": the same without documents > --long-rows gen rows (default 32,768: the
108k-row deep trace is a single whole-document draw here, while the trainer spreads it over ~13 steps as 8k windows). 90 % CI: bootstrap over documents (multinomial counts c; pairs of copies of the same document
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
    return {"G2": G2, "trSigma_row": tr_row, "h2": h2, "nbar": nbar, "B_pos": tr_row / G2 if G2 > 0 else float("inf"),      # |G|^2 <= 0: noise scale unbounded
            "snr_per_pos": G2 / tr_row, "doc_G2": Gu2, "doc_trSigma": tru, "doc_B_docs": tru / Gu2 if Gu2 > 0 else float("inf"),
            "h2_top1pct_share": float(np.sort(c * (e - 2 * n * loo + n * n * G2))[::-1][:max(1, len(n) // 100)].sum() / (h2 * C))}


def summarize(K, e, n, boot, seed=0):
    p = est(K, e, n); rng = np.random.default_rng(seed); N = len(n)
    B = [est(K, e, n, rng.multinomial(N, np.full(N, 1.0 / N)).astype(float)) for _ in range(boot)]
    q = lambda k: [float(np.quantile([b[k] for b in B], z, method="inverted_cdf")) for z in (0.05, 0.95)]       # no interpolation (inf draws stay inf)
    neg = lambda k: int(sum(1 for b in B if not b[k] > 0))
    p["ci90"] = {k: q(k) for k in ("G2", "trSigma_row", "B_pos", "snr_per_pos", "doc_G2", "doc_B_docs")}
    p["boot_G2_nonpositive"] = neg("G2"); p["boot_doc_G2_nonpositive"] = neg("doc_G2"); p["boot"] = boot
    p["B_docs"] = p["B_pos"] / p["nbar"]; p["doc_B_pos"] = p["doc_B_docs"] * p["nbar"]
    p["ci90"]["doc_B_pos"] = [x * p["nbar"] for x in p["ci90"]["doc_B_docs"]]
    return p


def top_docs(K, e, n, meta, k=10):
    """the documents with the largest |h_d|^2 = e_d - 2 n_d <g_d, G>_loo + n_d^2 |G|^2 (share of the sum)"""
    G2 = est(K, e, n)["G2"]; dK = np.diag(K); loo = (K.sum(1) - dK) / (n.sum() - n)
    h = e - 2 * n * loo + n * n * G2; o = np.argsort(-h)[:k]
    return [{"it": meta[j]["it"], "g": meta[j]["g"], "i": meta[j]["i"], "rows": int(n[j]), "share": float(h[j] / h.sum())} for j in o]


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


def step_check(d, G2, tr_row, max_step=None):
    p = os.path.join(d, "meas347.jsonl")
    if not os.path.exists(p): return None
    st = [json.loads(l) for l in open(p) if l.strip()]
    st = [r for r in st if r["kind"] == "step" and r["rows"] > 0 and (max_step is None or r["step"] <= max_step)]
    obs = np.array([sum(r["G_sq"]) for r in st]); R = np.array([r["rows"] for r in st], float)
    pred = G2 + tr_row / R
    return {"steps": len(st), "rows_per_step_mean": float(R.mean()), "obs_mean_Gstep_sq": float(obs.mean()), "pred_mean_Gstep_sq": float(pred.mean()),
            "obs_over_pred": float(obs.mean() / pred.mean())}


def paired(A, B, boot, long_rows, seed=1):
    """lead 12-12 (shipped vs V1.1): ratios A / B of |G|^2, tr Sigma_row and B_noise on the documents both runs finished (same plan / order: keyed by item, golden,
    doc), the same bootstrap counts applied to both runs (paired over documents); all documents and without documents > long_rows rows"""
    (KA, eA, nA, mA), (KB, eB, nB, mB) = A, B
    ia = {(r["it"], r["g"], r["i"]): j for j, r in enumerate(mA)}; ib = {(r["it"], r["g"], r["i"]): j for j, r in enumerate(mB)}
    common = [k for k in ia if k in ib]; xa = np.array([ia[k] for k in common]); xb = np.array([ib[k] for k in common])
    assert np.array_equal(nA[xa], nB[xb]), "the two runs' documents differ in gen rows"
    out = {"docs": len(common)}
    for lab, keep in (("all", np.ones(len(common), bool)), ("short", nA[xa] <= long_rows)):
        a_, b_ = xa[keep], xb[keep]; KAs, KBs = KA[np.ix_(a_, a_)], KB[np.ix_(b_, b_)]; n = nA[a_]; N = len(n)
        f = lambda c: (est(KAs, eA[a_], n, c), est(KBs, eB[b_], n, c))
        rat = lambda x, y: {"G2": x["G2"] / y["G2"], "trSigma_row": x["trSigma_row"] / y["trSigma_row"], "snr_per_pos": x["snr_per_pos"] / y["snr_per_pos"],
                            "B_pos": x["trSigma_row"] / x["G2"] / (y["trSigma_row"] / y["G2"]) if x["G2"] > 0 and y["G2"] > 0 else float("nan")}
        pa, pb = f(None); r0 = rat(pa, pb); rng = np.random.default_rng(seed)
        bs = [rat(*f(rng.multinomial(N, np.full(N, 1.0 / N)).astype(float))) for _ in range(boot)]
        q = lambda k: [float(np.nanquantile([b[k] for b in bs], z)) for z in (0.05, 0.95)]
        out[lab] = {"docs": int(N), "A": {k: pa[k] for k in ("G2", "trSigma_row", "B_pos", "snr_per_pos")}, "B": {k: pb[k] for k in ("G2", "trSigma_row", "B_pos", "snr_per_pos")},
                    "ratio": r0, "ratio_ci90": {k: q(k) for k in r0}, "B_ratio_undefined_draws": int(sum(1 for b in bs if not np.isfinite(b["B_pos"])))}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--json", default=None); ap.add_argument("--log", default=None)
    ap.add_argument("--max-step", type=int, default=None); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--pair", default=None, help="LABEL_A,LABEL_B: paired ratios A / B (|G|^2, tr Sigma, B_noise) over the common documents")
    ap.add_argument("--long-rows", type=float, default=32768, help="the sensitivity read leaves out documents with more gen rows than this")
    x = ap.parse_args(); res = {}; line = []; keep_for_pair = {}
    for spec in x.runs:
        lab, _, d = spec.partition("=")
        info, meta, S = load(d, x.max_step); T = len(info["keys"]); t0 = time.time()
        Kt = grams(S); del S
        n = np.array([r["rows"] for r in meta], float); et = np.array([r["sq"] for r in meta], float).T
        R = {"docs": len(meta), "rows": float(n.sum()), "max_step": max(r["steps"][1] for r in meta), "keys": info["keys"], "m": info["m"]}
        R["all"] = summarize(Kt.sum(0), et.sum(0), n, x.boot)
        R["per_tensor"] = [summarize(Kt[t], et[t], n, max(200, x.boot // 4)) for t in range(T)]
        R["top_docs"] = top_docs(Kt.sum(0), et.sum(0), n, meta)
        keep = n <= x.long_rows; Ks = Kt.sum(0)[np.ix_(keep, keep)]               # sensitivity: without the very long documents (whole-document draws of a
        R["short"] = summarize(Ks, et.sum(0)[keep], n[keep], x.boot)               # trace the trainer spreads over many steps as windows)
        R["short"]["excluded"] = [{"g": meta[j]["g"], "i": meta[j]["i"], "rows": int(n[j])} for j in np.flatnonzero(~keep)]
        R["sketch_check"] = sketch_check(meta, T); R["step_check"] = step_check(d, R["all"]["G2"], R["all"]["trSigma_row"], x.max_step)
        sc = R["step_check"]; our = sc["rows_per_step_mean"] if sc else float("nan"); R["our_batch_positions"] = our
        A = R["all"]; R["snr_at_our_batch"] = our * A["snr_per_pos"]; R["snr_at_our_batch_ci90"] = [our * x for x in A["ci90"]["snr_per_pos"]]
        res[lab] = R
        if x.pair and lab in x.pair.split(","): keep_for_pair[lab] = (Kt.sum(0), et.sum(0), n, meta)
        print(f"{lab}: {R['docs']} documents, {R['rows']:.0f} gen rows (to step {R['max_step']}), nbar {A['nbar']:.0f} rows; Gram + {x.boot} bootstraps in {time.time() - t0:.0f} s")
        print(f"  rw: |G|^2 {A['G2']:.4g} [{A['ci90']['G2'][0]:.4g}, {A['ci90']['G2'][1]:.4g}] (bootstraps <= 0: {A['boot_G2_nonpositive']}), tr Sigma_row {A['trSigma_row']:.4g}, "
              f"B_noise {A['B_pos']:.0f} positions [{A['ci90']['B_pos'][0]:.0f}, {A['ci90']['B_pos'][1]:.0f}] = {A['B_docs']:.1f} docs; "
              f"SNR at our batch ({our:.0f} positions) {R['snr_at_our_batch']:.3f} [{R['snr_at_our_batch_ci90'][0]:.3f}, {R['snr_at_our_batch_ci90'][1]:.3f}]; "
              f"top 1 % of documents carry {A['h2_top1pct_share']:.0%} of tr Sigma")
        print(f"  doc unit (w347's, docs equal): B {A['doc_B_docs']:.1f} docs [{A['ci90']['doc_B_docs'][0]:.1f}, {A['ci90']['doc_B_docs'][1]:.1f}] = "
              f"{A['doc_B_pos']:.0f} positions [{A['ci90']['doc_B_pos'][0]:.0f}, {A['ci90']['doc_B_pos'][1]:.0f}] (bootstraps |G|^2 <= 0: {A['boot_doc_G2_nonpositive']})")
        for t, P in enumerate(R["per_tensor"]):
            print(f"  {info['keys'][t].split('layers.')[-1]}: B_noise {P['B_pos']:.0f} positions [{P['ci90']['B_pos'][0]:.0f}, {P['ci90']['B_pos'][1]:.0f}], |G|^2 {P['G2']:.3g}, "
                  f"tr Sigma_row {P['trSigma_row']:.3g} (bootstraps |G|^2 <= 0: {P['boot_G2_nonpositive']})")
        print("  sketch check (pair error / (|g_a||g_b|), rms / max): " + ", ".join(f"{c['rms']:.2e} / {c['max_abs']:.2e}" for c in R["sketch_check"]["pair_err_over_norms"] if c["n"]))
        Z = R["short"]
        print(f"  without the {len(Z['excluded'])} documents > {x.long_rows:.0f} rows ({', '.join(str(t['rows']) for t in Z['excluded'])} rows): B_noise {Z['B_pos']:.0f} positions "
              f"[{Z['ci90']['B_pos'][0]:.0f}, {Z['ci90']['B_pos'][1]:.0f}], |G|^2 {Z['G2']:.4g} [{Z['ci90']['G2'][0]:.4g}, {Z['ci90']['G2'][1]:.4g}], tr Sigma_row {Z['trSigma_row']:.4g}, "
              f"SNR at our batch {our * Z['snr_per_pos']:.3f} [{our * Z['ci90']['snr_per_pos'][0]:.3f}, {our * Z['ci90']['snr_per_pos'][1]:.3f}], top 1 % carry {Z['h2_top1pct_share']:.0%}")
        print("  top documents of tr Sigma (rows, share): " + ", ".join(f"{t['g']}:{t['i']} ({t['rows']}, {t['share']:.0%})" for t in R["top_docs"][:6]))
        if sc: print(f"  step check: mean exact |G_step|^2 {sc['obs_mean_Gstep_sq']:.4g} vs predicted {sc['pred_mean_Gstep_sq']:.4g} (ratio {sc['obs_over_pred']:.3f}) over {sc['steps']} steps")
        line.append(f"{lab}: B_noise {A['B_pos']:.0f} positions [{A['ci90']['B_pos'][0]:.0f}, {A['ci90']['B_pos'][1]:.0f}] ({A['B_docs']:.1f} docs, {R['docs']} docs to step "
                    f"{R['max_step']}), SNR at our batch {our:.0f} = {R['snr_at_our_batch']:.2f}; per tensor "
                    + ", ".join(f"{P['B_pos']:.0f}" for P in R["per_tensor"]) + f"; doc-unit {A['doc_B_pos']:.0f} [{A['ci90']['doc_B_pos'][0]:.0f}, {A['ci90']['doc_B_pos'][1]:.0f}]; without docs > {x.long_rows:.0f} rows "
                    + f"{R['short']['B_pos']:.0f} [{R['short']['ci90']['B_pos'][0]:.0f}, {R['short']['ci90']['B_pos'][1]:.0f}]")
    if x.pair:
        la, lb = x.pair.split(","); P = paired(keep_for_pair[la], keep_for_pair[lb], max(500, x.boot // 2), x.long_rows); res[f"pair:{la}/{lb}"] = P
        for k in ("all", "short"):
            z = P[k]; r, c = z["ratio"], z["ratio_ci90"]
            print(f"{la} / {lb} ({k}, {z['docs']} common docs): |G|^2 {z['A']['G2']:.4g} vs {z['B']['G2']:.4g} = x{r['G2']:.3f} [{c['G2'][0]:.3f}, {c['G2'][1]:.3f}]; "
                  f"tr Sigma_row {z['A']['trSigma_row']:.4g} vs {z['B']['trSigma_row']:.4g} = x{r['trSigma_row']:.3f} [{c['trSigma_row'][0]:.3f}, {c['trSigma_row'][1]:.3f}]; "
                  f"B_noise {z['A']['B_pos']:.0f} vs {z['B']['B_pos']:.0f} = x{r['B_pos']:.3f} [{c['B_pos'][0]:.3f}, {c['B_pos'][1]:.3f}] ({z['B_ratio_undefined_draws']} draws undefined); "
                  f"SNR per position x{r['snr_per_pos']:.3f} [{c['snr_per_pos'][0]:.3f}, {c['snr_per_pos'][1]:.3f}]")
        z = P["all"]; zs = P["short"]
        line.append(f"{la}/{lb}: B_noise x{z['ratio']['B_pos']:.2f} [{z['ratio_ci90']['B_pos'][0]:.2f}, {z['ratio_ci90']['B_pos'][1]:.2f}], |G|^2 x{z['ratio']['G2']:.2f} "
                    f"[{z['ratio_ci90']['G2'][0]:.2f}, {z['ratio_ci90']['G2'][1]:.2f}], tr Sigma x{z['ratio']['trSigma_row']:.2f} [{z['ratio_ci90']['trSigma_row'][0]:.2f}, "
                    f"{z['ratio_ci90']['trSigma_row'][1]:.2f}]; without long docs B_noise x{zs['ratio']['B_pos']:.2f} [{zs['ratio_ci90']['B_pos'][0]:.2f}, {zs['ratio_ci90']['B_pos'][1]:.2f}]")
    if x.json:
        os.makedirs(os.path.dirname(os.path.abspath(x.json)), exist_ok=True)
        json.dump(res, open(x.json + ".part", "w"), indent=1); os.replace(x.json + ".part", x.json)
    if x.log and line:
        os.environ["TZ"] = "America/Chicago"; time.tzset(); ts = time.strftime("%m-%d %I:%M %p %Z")
        with open(x.log, "a") as f: f.write(f"{ts} BNOISE-SKETCH " + "; ".join(line) + "\n")


if __name__ == "__main__":
    main()
