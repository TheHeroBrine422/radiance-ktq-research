#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""resolve364.py BETA.npy OUTDIR [--sizes 5,10,20] (w364, INDEX #354; step (b) of RULES.md, only after validation (a) passed) -- the credible equal-bit swaps of the fitted price model.
BETA.npy = beta draws (S x 336, log-KL change per K per unit, fit364.py fit --final). A swap raises unit i by s_i and lowers unit j by s_j on the 1/8 K grid with numel_i s_i = numel_j s_j exactly
(bits unchanged), both steps inside the encoded range (s_i <= K_p - K_s, s_j <= K_s - K_m); its gain per draw is -(s_i beta_i - s_j beta_j) (positive = lower KL). Pairs with P(gain > 0) >= 0.95 are
kept, ranked by posterior-mean gain, picked greedily with no unit in two swaps; nested candidates top-k (k in --sizes, plus all credible) are written only while their summed gain (draws) has
P(gain > 0) >= 0.95; each candidate as OUTDIR/cand-<k>_full_K.tsv (quantmix327 KTSV, every key; the shipped K for the unmoved units) + OUTDIR/resolve364.json (pairs, gains, CIs, byte distance)."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
ap = argparse.ArgumentParser(); ap.add_argument("beta"); ap.add_argument("out"); ap.add_argument("--sizes", default="5,10,20"); ap.add_argument("--p", type=float, default=0.95)
ap.add_argument("--units", default=f"{ROOT}/data/w364/units364.json"); a = ap.parse_args()
U = json.load(open(a.units))["units"]; beta = np.load(a.beta); S, N = beta.shape; os.makedirs(a.out, exist_ok=True)
n = np.array([u["numel"] for u in U], float); Ks = np.array([u["K_s"] for u in U]); up_cap = np.array([u["K_p"] - u["K_s"] for u in U]); dn_cap = np.array([u["K_s"] - u["K_m"] for u in U])
Bstar = float((n * Ks).sum()); G = 8; pairs = []
for si in (1, 2):                                                          # s_i in {1/8, 2/8} K
    for i in range(N):
        if si / G > up_cap[i] + 1e-9: continue
        sj = si * n[i] / n                                                  # j's step in units of 1/8: must be an integer in 1..4 and inside j's range
        for j in np.nonzero((np.abs(sj - np.round(sj)) < 1e-9) & (np.round(sj) >= 1) & (np.round(sj) / G <= dn_cap + 1e-9))[0]:
            if j == i: continue
            pairs.append((i, int(j), si, int(round(sj[j]))))
print(len(pairs), "exact equal-bit swap options")
P = np.array(pairs); gain = -(P[:, 2:3] / G * beta[:, P[:, 0]].T - P[:, 3:4] / G * beta[:, P[:, 1]].T)       # (pairs, draws): -(s_i beta_i - s_j beta_j)
mean = gain.mean(1); pr = (gain > 0).mean(1); ok = pr >= a.p
print(f"{ok.sum()} credible swaps (P(gain > 0) >= {a.p}); best posterior-mean gain {mean[ok].max() if ok.any() else float('nan'):+.5f} (log KL)")
order = [k for k in np.argsort(-mean) if ok[k]]; used = set(); sel = []
for k in order:
    i, j = pairs[k][0], pairs[k][1]
    if i in used or j in used: continue
    used |= {i, j}; sel.append(k)
rec = {"credible_swaps": int(ok.sum()), "greedy_disjoint": len(sel), "candidates": {}, "p": a.p}
sizes = [int(x) for x in a.sizes.split(",")] + [len(sel)]
for kk in sorted(set(min(s_, len(sel)) for s_ in sizes)):
    if kk == 0: continue
    ch = sel[:kk]; tot = gain[ch].sum(0); lo, hi = np.percentile(tot, [5, 95]); pj = float((tot > 0).mean())
    step = np.zeros(N)
    for k in ch: i, j, si, sj = pairs[k]; step[i] += si / G; step[j] -= sj / G
    dist = float((n * np.abs(step)).sum() / Bstar); net = float((n * step).sum() / Bstar)
    rec["candidates"][str(kk)] = {"swaps": [[U[pairs[k][0]]["unit"], U[pairs[k][1]]["unit"], pairs[k][2] / G, pairs[k][3] / G, float(mean[k]), float(pr[k])] for k in ch],
                                  "joint_gain_mean": float(tot.mean()), "joint_gain_ci90": [float(lo), float(hi)], "joint_P_gain_pos": pj, "byte_distance": dist, "net_bits_rel": net, "credible": bool(pj >= a.p and lo > 0)}
    if pj >= a.p and lo > 0:
        with open(f"{a.out}/cand-{kk}_full_K.tsv", "w") as f:
            for u, st in zip(U, step):
                for key in u["keys"]: f.write(f"{key}\t{u['K_s'] + st:g}\n")
    print(f"top-{kk}: predicted log-KL change {-tot.mean():+.4f} [{-hi:+.4f}, {-lo:+.4f}], P(gain>0) {pj:.2f}, byte distance {dist:.3%}, net bits {net:+.2e}", "(KTSV written)" if pj >= a.p and lo > 0 else "(not credible: no KTSV)")
json.dump(rec, open(f"{a.out}/resolve364.json", "w"), indent=1)
