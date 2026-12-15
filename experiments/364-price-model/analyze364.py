#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyze364.py (w364, INDEX #354) -- the pre-registered validation tables (RULES.md) from the fit jsons, and the band-level prices from the final fit's beta draws.
  analyze364.py FITDIR Y.json OUT.md   (FITDIR holds fit364.json, fit364-noomega.json, fit364-final.json.beta-g2.npy)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit364 import Design

fd, yj, out = sys.argv[1:4]
dz = Design(); Y = json.load(open(yj)); J = Y["_joint"]["f2cxA"]; L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))
fit = json.load(open(f"{fd}/fit364.json")); fn = json.load(open(f"{fd}/fit364-noomega.json")); H = ["H1", "H2", "H3", "H4", "H5"]

P("## Validation (a): held-out H1-H5 on F2-CX A (fit on 26 D + 6 W mixes)\n")
P("| model | inside 90 % PI | R² (about held-out mean) | RMSE | PI half-width | REML nll | sa | sb | tau | sx |\n|---|---|---|---|---|---|---|---|---|---|")
for nm, d in (("Omega (pre-registered)", fit), ("independent per-mix noise (--noomega)", fn)):
    for k, m in d["models"].items():
        h = m["heldout"]; hp = m["hyper_median"]
        P(f"| {k} [{nm}] | {h['inside90']}/5 | {h['r2']:.3f} | {h['rmse']:.4f} | ±{h['pi_halfwidth']:.4f} | {m['reml_nll']:.2f} | " + " | ".join(f"{hp[x]:.5f}" if x in hp else "-" for x in ("sa", "sb", "tau", "sx")) + " |")
P("\n### Predicted vs measured per held-out mix (full:g2, Omega)\n\n| mix | kind | measured y | pred | 90 % PI | inside | band-only pred | grad-only pred |\n|---|---|---|---|---|---|---|---|")
h = fit["models"]["full:g2"]["heldout"]; hb = fit["models"]["band:g2"]["heldout"]; hg = fit["models"]["grad:g2"]["heldout"]
for i, m in enumerate(H):
    P(f"| {m} | {dz.kind[m]} | {h['y'][i]:+.4f} | {h['pred'][i]:+.4f} | [{h['lo'][i]:+.4f}, {h['hi'][i]:+.4f}] | {'yes' if h['lo'][i] <= h['y'][i] <= h['hi'][i] else 'NO'} | {hb['pred'][i]:+.4f} | {hg['pred'][i]:+.4f} |")
for nm, ix in (("band-level H1-H3", [0, 1, 2]), ("within-band H4-H5", [3, 4])):
    P(f"\n- {nm}: " + ", ".join(f"{k} RMSE {np.sqrt(np.mean((np.array(m['y'])[ix] - np.array(m['pred'])[ix]) ** 2)):.4f}" for k, m in (("full", h), ("band-only", hb), ("grad-only", hg), ("band+grad", fit['models']['bandgrad:g2']['heldout']))))

# the within-band component: y against Delta . g2 over all within-band mixes (W + H4/H5); band sums ~ 0 so band effects cancel (diagnostic, unweighted OLS)
ids = J["ids"]; y = np.array(J["y"]); Om = np.array(J["cov"]); pos = {m: i for i, m in enumerate(ids)}
wb = [m for m in ids if dz.kind[m] not in ("band", "heldout-band")]; r = dz.rows(wb); x = dz.Delta[r] @ dz.g["g2"]; yy = np.array([y[pos[m]] for m in wb])
A = np.c_[np.ones(len(x)), x]; coef, *_ = np.linalg.lstsq(A, yy, rcond=None); res = yy - A @ coef
sub = np.array([[Om[pos[a_], pos[b_]] for b_ in wb] for a_ in wb])
P(f"\n- within-band mixes alone ({len(wb)}: W01-W06, H4, H5; see withinband364.py for the GLS): y vs Δ·g2 slope {coef[1]:.3f} (price calibration b), corr {np.corrcoef(x, yy)[0, 1]:.3f}, spread of y {yy.std():.4f} vs OLS residual {res.std(ddof=2):.4f}; mean bootstrap SE of one mix {np.sqrt(np.diag(sub)).mean():.4f}")

P("\n### What the gradient covariates add (held-out R² / REML, Omega fit)\n")
for a_, b_ in (("band:g2", "bandgrad:g2"), ("bandgrad:g2", "full:g2"), ("grad:g2", "bandgrad:g2"), ("full:g2", "full:both")):
    P(f"- {a_} → {b_}: R² {fit['models'][a_]['heldout']['r2']:.3f} → {fit['models'][b_]['heldout']['r2']:.3f}; REML nll {fit['models'][a_]['reml_nll']:.2f} → {fit['models'][b_]['reml_nll']:.2f}; PI half-width {fit['models'][a_]['heldout']['pi_halfwidth']:.4f} → {fit['models'][b_]['heldout']['pi_halfwidth']:.4f}")
for k in ("full:g2", "full:g1", "full:both"):
    f_ = fit["models"][k]["fixed"]; it = fit["models"][k]["interaction_test"]
    P(f"- {k}: c0 {f_['c0'][0]:+.4f} ± {f_['c0'][1]:.4f}; lam {f_['lam'][0]:+.5f} ± {f_['lam'][1]:.5f} per 0.001 bits; " + "; ".join(f"{n} {v[0]:.3f} ± {v[1]:.3f}" for n, v in f_.items() if n.startswith("b_"))
      + f"; interaction test {it['mean_dlogdens']:+.3f} (90 % CI {it['ci90'][0]:+.3f}, {it['ci90'][1]:+.3f}) keep={it['keep']}")

P("\n### Held-out on F2-XC A (second slice, diagnostic)\n\n| mix | y F2-CX A | y F2-XC A | pred (F2-CX A fit) |\n|---|---|---|---|")
xc = [Y[m]["f2xcA"]["y"] for m in H]; cx = [Y[m]["f2cxA"]["y"] for m in H]
for i, m in enumerate(H): P(f"| {m} | {cx[i]:+.4f} | {xc[i]:+.4f} | {h['pred'][i]:+.4f} |")
cc = np.polyfit(cx, xc, 1); cp = np.polyfit(h["pred"], xc, 1)
P(f"\n- slope XC on CX measured {cc[0]:.2f} (corr {np.corrcoef(cx, xc)[0, 1]:.2f}); slope XC on predicted {cp[0]:.2f} (corr {np.corrcoef(h['pred'], xc)[0, 1]:.2f}); mean offset XC − CX {np.mean(np.array(xc) - np.array(cx)):+.4f}")

# band-level prices from the final fit
bs = np.load(f"{fd}/fit364-final.json.beta-g2.npy"); N = dz.numel.sum()
P(f"\n## Band prices (final fit, all 37 mixes, full:g2; {bs.shape[0]} joint beta draws)\n")
P("price = Δ ln KL per +1 trunk-bpw if the band alone is raised (Σ_i β_i · N_trunk / n_band; negative = KL falls with bits); per-K = Σ_i β_i (ln KL per +1 K of every unit in the band). 90 % CI from the draws. g2 only = Σ g2 (the uncalibrated gradient price, b = 1).\n")
P("| band | units | trunk share | Σβ per K [90 % CI] | price per trunk-bpw [90 % CI] | g2 only (b=1) per trunk-bpw |\n|---|---|---|---|---|---|")
for bi, b in enumerate(dz.bands):
    sel = dz.band == bi; n_b = dz.numel[sel].sum(); s = np.percentile(bs[:, sel].sum(1), [50, 5, 95]); pr = s * N / n_b; g1_ = dz.g["g2"][sel].sum() * N / n_b
    P(f"| {b} | {int(sel.sum())} | {n_b / N * 100:.1f} % | {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}] | {pr[0]:+.3f} [{pr[1]:+.3f}, {pr[2]:+.3f}] | {g1_:+.3f} |")
tot = bs.sum(1); P(f"\n- whole trunk: Σβ per K {np.median(tot):+.4f} [{np.percentile(tot, 5):+.4f}, {np.percentile(tot, 95):+.4f}] = ln KL per +1 trunk-bpw at the shipped 2.50.")
P("\n| family | price per trunk-bpw [90 % CI] |\n|---|---|")
for fi, f in enumerate(dz.fams):
    sel = dz.fam == fi; v = np.percentile(bs[:, sel].sum(1) * N / dz.numel[sel].sum(), [50, 5, 95]); P(f"| {f} | {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] |")
m_ = bs.mean(0); sd = bs.std(0)
P(f"\n- unit level: β_i per K median {np.median(m_):+.5f}; |mean|/sd > 2 for {(np.abs(m_) / sd > 2).sum()} / {len(m_)} units; between-unit sd of the posterior means {m_.std():.5f} vs the mean posterior sd {sd.mean():.5f}")
open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
