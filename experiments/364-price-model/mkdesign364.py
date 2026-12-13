#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkdesign364.py UNITS.json OUTDIR (w364, INDEX #354) -- the design mixes and the held-out validation mixes (seed 364; see RULES.md).
Every unit sits at its K_m (-1/2, clipped) or K_p (+1/2); a mix is a sign per unit. Kinds:
  D01..D26  band-level: all units of a band share the sign; the 26 sign vectors (24 bands) are picked from a pool of byte-balanced Rademacher vectors (|bits - shipped| <= 0.1 %
            of the shipped trunk bits) by an exchange search maximizing log det [1, S]'(...) (D-optimal: near-orthogonal, balanced columns)
  W01..W06  within-band: signs per unit, exactly half + / half - in every band (so bytes are balanced); W01-2 pure random, W03-4 tilted by the second-order price g2
            (score = -z(g2 within band) + N(0, 1): the units with the most error energy to gain tend to get +), W05-6 tilted the same way by the first-order g1
  H1..H3    held-out band-level: fresh random pool vectors (not in D, not the negation of a D row)
  H4, H5    held-out within-band: pure random half / half signs per band (fresh seeds)
Output OUTDIR/design364.json (per mix: kind, sign per unit, K per unit, bit imbalance vs shipped, band signs), OUTDIR/mix-<ID>_full_K.tsv (quantmix327 KTSV: every trunk key, tab, K)
and OUTDIR/design-report.json (column sums, max |column correlation|, log det, per-mix byte imbalance)."""
import json, math, os, sys
import numpy as np

SEED = 364; TOL = 0.001; N_D = 26; POOL = 4000000


def main(units_path, out):
    U = json.load(open(units_path))["units"]; os.makedirs(out, exist_ok=True)
    bands = sorted({u["band"] for u in U}); bi = {b: i for i, b in enumerate(bands)}; nb = len(bands)
    band_of = np.array([bi[u["band"]] for u in U]); numel = np.array([u["numel"] for u in U], float)
    Ks = np.array([u["K_s"] for u in U]); Km = np.array([u["K_m"] for u in U]); Kp = np.array([u["K_p"] for u in U])
    Bstar = float((numel * Ks).sum())
    dm = Km - Ks; dp = Kp - Ks                                              # signed steps (the clipped units step -0.25 / -0.125 ..)

    def bits(sign_u):                                                       # relative bit imbalance of a per-unit sign vector (+1 -> K_p, -1 -> K_m)
        return float((numel * np.where(sign_u > 0, dp, dm)).sum() / Bstar)

    rng = np.random.default_rng(SEED)
    # ---- band-level pool (vectorized: the bit imbalance of a band-level vector is a sum of per-band contributions for the + and the - choice)
    cp = np.array([(numel * dp)[band_of == b].sum() / Bstar for b in range(nb)]); cm = np.array([(numel * dm)[band_of == b].sum() / Bstar for b in range(nb)])
    pools = []
    for _ in range(POOL // 500000):
        S = rng.choice(np.array([-1, 1], np.int8), size=(500000, nb)); imb = np.where(S > 0, cp, cm).sum(1)
        pools.append(S[np.abs(imb) <= TOL])
    pool = np.vstack(pools); print(f"pool {len(pool)} / {POOL} byte-balanced (|dbits| <= {TOL:.1%})")
    # antipodal duplicates are allowed in the pool but kept out of the design (a row and its negation carry the same information about main effects)
    key = lambda s: tuple(s) if s[0] > 0 else tuple(-s)
    seen = set(); uniq = []
    for s in pool:
        if key(s) not in seen: seen.add(key(s)); uniq.append(s)
    pool = np.array(uniq)
    # ---- D-optimal exchange
    X = lambda rows: np.hstack([np.ones((len(rows), 1)), rows])
    obj = lambda rows: np.linalg.slogdet(X(rows).T @ X(rows))[1] - 0.25 * float((np.maximum(np.abs(rows.sum(0)) - 2, 0) ** 2).sum())   # log det, penalty: a band + in 12..14 of 26 mixes
    best = None
    for rest in range(5):
        idx = list(rng.choice(len(pool), N_D, replace=False))
        cur = obj(pool[idx])
        for sweep in range(8):
            improved = False
            for r in range(N_D):
                cand = rng.choice(len(pool), 1500, replace=False)
                for c in cand:
                    if c in idx: continue
                    new = idx.copy(); new[r] = c; ld = obj(pool[new])
                    if ld > cur + 1e-9: idx, cur, improved = new, ld, True
            if not improved: break
        if best is None or cur > best[0]: best = (cur, idx)
    ld, idx = best; D = pool[idx]; ld = float(np.linalg.slogdet(X(D).T @ X(D))[1])
    # sort the rows so that consecutive mixes are different (no effect on the fit); keep order of the search
    colsum = D.sum(0); R = np.corrcoef(D.T); np.fill_diagonal(R, 0)
    print(f"D-opt log det {ld:.2f} (max possible {(nb+1)*math.log(N_D):.2f}); band column sums {sorted(set(colsum.tolist()))}; max |corr| {np.abs(R).max():.3f}")
    # ---- held-out band-level
    dk = {key(d) for d in D}; rest = [s for s in pool[:20000] if key(s) not in dk]
    H = np.array([rest[i] for i in rng.choice(len(rest), 3, replace=False)])

    # ---- within-band mixes
    g2 = np.array([u["g2"] for u in U]); g1 = np.array([u["g1"] for u in U])

    def within(rg, tilt=None):
        for _ in range(2000):
            s = np.zeros(len(U), int)
            for b in range(nb):
                ix = np.where(band_of == b)[0]; n = len(ix); assert n % 2 == 0
                if tilt is None: score = rg.normal(size=n)
                else:
                    t = -tilt[ix]; score = (t - t.mean()) / (t.std() + 1e-30) + rg.normal(size=n)
                order = np.argsort(-score); s[ix[order[: n // 2]]] = 1; s[ix[order[n // 2:]]] = -1
            if abs(bits(s)) <= TOL: return s
        raise RuntimeError("no balanced within-band draw")

    mixes = {}
    for i, s in enumerate(D): mixes[f"D{i+1:02d}"] = ("band", s[band_of])
    wr = np.random.default_rng(SEED + 1)
    for i in range(1, 7):
        mixes[f"W{i:02d}"] = ("within-random" if i <= 2 else "within-tilt-g2" if i <= 4 else "within-tilt-g1", within(wr, None if i <= 2 else g2 if i <= 4 else g1))
    for i, s in enumerate(H): mixes[f"H{i+1}"] = ("heldout-band", s[band_of])
    hr = np.random.default_rng(SEED + 2)
    for i in (4, 5): mixes[f"H{i}"] = ("heldout-within", within(hr))
    rec = {"seed": SEED, "bands": bands, "bits_shipped": Bstar, "mixes": {}}; rep = {"per_mix": {}}
    for mid, (kind, s) in mixes.items():
        K = np.where(s > 0, Kp, Km); keyK = {}
        for u, k in zip(U, K):
            for kk in u["keys"]: keyK[kk] = float(k)
        with open(f"{out}/mix-{mid}_full_K.tsv.part", "w") as f:
            for kk, k in keyK.items(): f.write(f"{kk}\t{k:g}\n")
        os.replace(f"{out}/mix-{mid}_full_K.tsv.part", f"{out}/mix-{mid}_full_K.tsv")
        bs = {b: int(round(s[band_of == bi[b]].mean())) if kind.startswith(("band", "heldout-band")) else None for b in bands}
        rec["mixes"][mid] = {"kind": kind, "sign": [int(x) for x in s], "bits_rel": bits(s), "n_plus": int((s > 0).sum()), "band_sign": bs,
                             "mean_K": float((numel * K).sum() / numel.sum())}
        rep["per_mix"][mid] = {"kind": kind, "bits_rel": bits(s), "n_plus": int((s > 0).sum())}
    rep["D_colsums"] = dict(zip(bands, colsum.tolist())); rep["D_max_abs_corr"] = float(np.abs(R).max()); rep["D_logdet"] = float(ld)
    Wm = np.array([mixes[f"W{i:02d}"][1] for i in range(1, 7)])
    rep["within_corr_with_g2"] = {f"W{i:02d}": float(np.corrcoef(mixes[f"W{i:02d}"][1], g2)[0, 1]) for i in range(1, 7)}
    rep["within_corr_with_g1"] = {f"W{i:02d}": float(np.corrcoef(mixes[f"W{i:02d}"][1], g1)[0, 1]) for i in range(1, 7)}
    json.dump(rec, open(f"{out}/design364.json", "w")); json.dump(rep, open(f"{out}/design-report.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_mix"}, indent=1)); print("max |bits_rel|", max(abs(v["bits_rel"]) for v in rep["per_mix"].values()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
