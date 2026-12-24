#!/usr/bin/env python3
"""test481.py AGG_A.npz|- AGG_B.npz BASE.json OUT.md [--slice L] (VM): PREREG.md's pass marks 1, 3, 4 on w464's recipes (test set), with the E_in + E_out baseline of base481.py and a bootstrap over recipes and documents
(KL documents and gradient documents drawn apart, both the same for all recipes).  Named beforehand: D2 (primary), D2win (second); the rest is descriptive.
D2doc was added after the first test set was read, for the fresh test (AGG_A = "-": student point only)."""
import argparse, json
import numpy as np
from cmp481 import Agg
from labels481 import read
from scipy.stats import rankdata

NB = 4000


def rho(x, y): x, y = rankdata(x), rankdata(y); return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("--slice", default="L"); a = ap.parse_args()
    A, B = Agg(a.a) if a.a != "-" else None, Agg(a.b); part = "G" if a.slice == "L" else "GT"; J = json.load(open(a.base)); rng = np.random.default_rng(4811)
    N = [n for n in B.ix if n.startswith("x464-") and n != "x464-root" and read(n, a.slice) is not None and n in J]
    k0 = read("root", a.slice)[0]; Y = np.array([read(n, a.slice)[0] - k0 for n in N]); d = B.sel(part); z = B.z; r = B.ix["x464-root"]
    q = {"D1": z["D1"].sum(1), "D2": z["D1"].sum(1) + z["Q_coh"], "D2diag": z["D1"].sum(1) + z["Q_diag"], "D2win": z["D1"].sum(1) + z["Q_win"], "D2doc": z["D1"].sum(1) + z["Q_doc"]}
    num, den = {}, {}
    for f, v in q.items(): num[f] = np.array([v[B.ix[n]][d] - v[r][d] for n in N]); den[f] = z["point_kl"][d] + v[r][d]
    for f in ("diag", "coh", "win") if A else (): v = A.z[f]; num[f + ".a"] = np.array([v[A.ix[n]][d] - v[A.ix["x464-root"]][d] for n in N]); den[f + ".a"] = v[A.ix["x464-root"]][d]
    v = z["diag"]; num["diag.b"] = np.array([v[B.ix[n]][d] - v[r][d] for n in N]); den["diag.b"] = v[r][d]
    e = lambda n: np.sum(list(J[n].values()), 0); e0 = e("x464-root"); E = np.array([100 * (e(n) / e0 - 1) for n in N]); base = {"E_in + E_out": .288 * E[:, 0] + 1.091 * E[:, 1], "E_out": E[:, 1]}
    y = 100 * Y.sum(1) / k0.sum(); ix = rng.integers(0, len(k0), (NB, len(k0))); yb = 100 * Y[:, ix].sum(2) / k0[ix].sum(1); se = yb.std(1); out = open(a.out, "w")
    ig = rng.integers(0, len(d), (NB, len(d))); x, xb = {}, {}
    for f in num: x[f] = 100 * num[f].sum(1) / den[f].sum(); xb[f] = 100 * num[f][:, ig].sum(2) / den[f][ig].sum(1)
    for f, v in base.items(): x[f] = v; xb[f] = np.repeat(v[:, None], NB, 1)
    F = list(x); print(f"# w464's recipes on slice {a.slice} ({len(k0)} documents), estimates on {part} ({len(d)} documents)\n\n| recipe | KL % |" + "".join(f" {f} |" for f in F) + "\n|---|---|" + "---|" * len(F), file=out)
    for i in np.argsort(y): print(f"| {N[i][5:]} | {y[i]:+.2f} ± {se[i]:.2f} |" + "".join(f" {x[f][i]:+.2f}" + (f" ± {xb[f][i].std():.2f}" if xb[f][i].std() > 0 else "") + " |" for f in F), file=out)
    for title, k in (("all recipes", np.ones(len(N), bool)), ("|KL| 0.3-1.5 %", (abs(y) >= .3) & (abs(y) <= 1.5))):
        k = np.nonzero(k)[0]
        if len(k) < 4: print(f"\n{title}: only {len(k)}", file=out); continue
        pick = k[rng.integers(0, len(k), (NB, len(k)))]; rm = lambda X, Yy: np.sqrt(((X - Yy) ** 2).mean()); b = np.arange(NB); big = k[(abs(y[k]) >= 1) & (abs(y[k]) >= 3 * se[k])]
        R = {f: np.array([rm(xb[f][pick[j], j], yb[pick[j], j]) for j in b]) for f in F}; S = {f: np.array([rho(xb[f][pick[j], j], yb[pick[j], j]) for j in b]) for f in F}; bs = "E_in + E_out"
        print(f"\n## {title} ({len(k)} recipes); 'predict 0' has RMSE {rm(0, y[k]):.2f} %\n\n| estimate | RMSE, % | RMSE / baseline's [95 %] | slope observed on predicted [95 %] | Spearman | Spearman above the baseline's | wrong sign at KL >= 1 % and 3 SE | KL lost by taking its first, % | best in its top 3 |\n|---|---|---|---|---|---|---|---|---|", file=out)
        for f in F:
            sl = [(xb[f][pick[j], j] * yb[pick[j], j]).sum() / max((xb[f][pick[j], j] ** 2).sum(), 1e-12) for j in b]; q3 = k[np.argsort(x[f][k])]
            print(f"| {f} | {rm(x[f][k], y[k]):.2f} | {rm(x[f][k], y[k]) / rm(x[bs][k], y[k]):.2f} [{', '.join('%.2f' % v for v in np.percentile(R[f] / R[bs], [2.5, 97.5]))}] | {(x[f][k] * y[k]).sum() / (x[f][k] ** 2).sum():.2f} [{', '.join('%.2f' % v for v in np.percentile(sl, [2.5, 97.5]))}]"
                  f" | {rho(x[f][k], y[k]):.2f} | {100 * np.mean(S[f] > S[bs]):.1f} % of draws | {int((np.sign(x[f][big]) != np.sign(y[big])).sum())} of {len(big)} | {y[q3[0]] - y[k].min():.2f} | {'yes' if y[k].min() in y[q3[:3]] else 'no'} |", file=out)
    out.close()


if __name__ == "__main__": main()
