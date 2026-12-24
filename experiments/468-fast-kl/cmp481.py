#!/usr/bin/env python3
"""cmp481.py AGG_A.npz AGG_B.npz OUT.md [--set dev|test] (VM): predictions of PREREG.md's estimates against the stored KL.  dev = K slices; test = w464's recipes (L, and TL against GT)."""
import argparse, json, sys
import numpy as np
from labels481 import CAND, ROOTS, boot, errs, read
from scipy.stats import spearmanr

NB = 1000


class Agg:
    def __init__(self, p): self.z = dict(np.load(p, allow_pickle=False)); self.ix = {n: i for i, n in enumerate(self.z["names"].tolist())}
    def sel(self, part): return np.nonzero(self.z["part"] == part)[0]

    def pred(self, n, form, ref, part="G"):
        """(prediction in %, document-bootstrap SE)"""
        z, d = self.z, self.sel(part); rng = np.random.default_rng(481); B = rng.integers(0, len(d), (NB, len(d)))
        if form in ("D1", "D2", "D2diag", "D2win"):
            q = lambda m: (z["D1"][self.ix[m]].sum(0) + {"D1": 0, "D2": z["Q_coh"][self.ix[m]], "D2diag": z["Q_diag"][self.ix[m]], "D2win": z["Q_win"][self.ix[m]]}[form])[d]
            v = q(n) - (q(ref) if ref else 0); b = z["point_kl"][d] + (q(ref) if ref else 0)
        else:
            a = z["d2"].sum(1) if form == "sq" else z[form]; b = a[self.ix[ref]][d]; v = a[self.ix[n]][d] - b
        return 100 * v.sum() / b.sum(), float(np.std(100 * v[B].sum(1) / b[B].sum(1)))


def table(rows, cols, out):
    print("| change | KL % |" + "".join(f" {c} |" for c in cols), file=out); print("|---|---|" + "---|" * len(cols), file=out)
    for r in rows: print(f"| {r['n']} | {r['y']:+.2f} ± {r['ye']:.2f} |" + "".join(f" {r[c][0]:+.2f} ± {r[c][1]:.2f} |" if r.get(c) else " - |" for c in cols), file=out)


def stats(rows, cols, out, title):
    print(f"\n**{title}** ({len(rows)} changes)\n\n| estimate | RMSE, % | slope observed on predicted [95 %] | Spearman | wrong sign at KL ≥ 1 % and 3 SE |\n|---|---|---|---|---|", file=out)
    y = np.array([r["y"] for r in rows]); ye = np.array([r["ye"] for r in rows]); print(f"| predict 0 | {np.sqrt((y ** 2).mean()):.2f} | | | |", file=out); rng = np.random.default_rng(1)
    for c in cols:
        k = np.array([bool(r.get(c)) for r in rows])
        if k.sum() < 4: continue
        x = np.array([r[c][0] for r in rows if r.get(c)]); yy, e = y[k], ye[k]; sl = lambda i: (x[i] * yy[i]).sum() / (x[i] ** 2).sum()
        bs = np.percentile([sl(rng.integers(0, len(x), len(x))) for _ in range(2000)], [2.5, 97.5]); big = (abs(yy) >= 1) & (abs(yy) >= 3 * e)
        print(f"| {c} (n {len(x)}) | {np.sqrt(((x - yy) ** 2).mean()):.2f} | {sl(np.arange(len(x))):.2f} [{bs[0]:.2f}, {bs[1]:.2f}] | {spearmanr(x, yy)[0]:.2f} | {int((np.sign(x[big]) != np.sign(yy[big])).sum())} of {int(big.sum())} |", file=out)


def base(n, ref):
    a, b = errs(n), errs(ref)
    if a is None or b is None: return None, None
    i, o = 100 * (a[0] / b[0] - 1), 100 * (a[1] / b[1] - 1); return (0.288 * i + 1.091 * o, 0.0), (o, 0.0)


def luck(A, B, out, F, rt):
    """does an estimate follow the KL of the same encode?  deviations from the candidate's mean over seeds 1-3"""
    y, X = [], {}
    for c in CAND:
        ms = [f"{c}-s{j}" for j in (1, 2, 3)]
        if not all(m in A.ix for m in ms): continue
        v = [100 * (read(m)[0].sum() / rt.sum() - 1) for m in ms]; y += list(np.array(v) - np.mean(v))
        for f in F + ["sq"]:
            for t, Z in (("a", A), ("b", B)): q = [Z.pred(m, f, "root")[0] for m in ms]; X.setdefault(f"{f}.{t}", []).extend(np.array(q) - np.mean(q))
        for f in ("D1", "D2"): q = [B.pred(m, f, "root")[0] for m in ms]; X.setdefault(f, []).extend(np.array(q) - np.mean(q))
    y = np.array(y); df = len(y) * 2 / 3
    print(f"\n## Encode luck (12 candidates x 3 seeds, deviations from the candidate's mean)\n\nKL: sd {np.sqrt((y ** 2).sum() / df):.2f} %\n\n| estimate | sd over seeds, % | correlation with the KL of the same encode |\n|---|---|---|", file=out)
    for k, v in X.items(): v = np.array(v); print(f"| {k} | {np.sqrt((v ** 2).sum() / df):.2f} | {np.corrcoef(v, y)[0, 1]:+.2f} |", file=out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out"); ap.add_argument("--set", default="dev"); a = ap.parse_args()
    A, B = Agg(a.a), Agg(a.b); out = open(a.out, "w"); F = ["diag", "coh", "win", "doc"]
    def row(n, y, ref, names, chg, part="G", bname=None):
        r = {"n": n, "y": y[0], "ye": y[1]}
        for f in F + ["sq"]:
            for t, Z in (("a", A), ("b", B)):
                v = [Z.pred(m, f, ref, part) for m in names if m in Z.ix]
                if v: r[f"{f}.{t}"] = (np.mean([q[0] for q in v]), np.sqrt(np.mean([q[1] ** 2 for q in v]) / len(v)))
        if chg:
            for f in ("D1", "D2", "D2diag", "D2win"):
                v = [B.pred(m, f, None if ref == "root-swj" else ref, part) for m in names if m in B.ix]
                if v: r[f] = (np.mean([q[0] for q in v]), np.sqrt(np.mean([q[1] ** 2 for q in v]) / len(v)))
        bs = [base(m, bname or ref) for m in names]; bs = [q for q in bs if q[0]]
        if bs: r["E"], r["Eout"] = ((np.mean([q[j][0] for q in bs]), 0.0) for j in (0, 1))
        return r
    cols = ["D2", "D1", "D2diag", "D2win"] + [f"{f}.{t}" for t in "ab" for f in F + ["sq"]] + ["E", "Eout"]
    if a.set == "dev":
        k0 = read("root-swj")[0]; rows = []
        for n in A.ix:
            if (n.startswith("fz-") or n.endswith("-fz") or n == "root-none") and read(n) is not None: rows.append(row(n, boot(read(n)[0], k0), "root-swj", [n], True))
        rows.sort(key=lambda r: r["y"]); print("## Frozen codes, development (against root-swj, K + K2 + K3)\n", file=out); table(rows, cols, out); stats(rows, cols, out, "Frozen codes, development")
        stats([r for r in rows if .3 <= abs(r["y"]) <= 1.5], cols, out, "of these 0.3-1.5 %")
        rt = np.mean([read(n)[0] for n in ROOTS if read(n) is not None], 0); rows = []; r0 = read("root")[0]
        for n in ("dial-attn-300", "dial-down-300", "dial-gdn-300", "dial-gu-300", "rand-p0106", "e0035-s1"):
            if n in A.ix: rows.append(row(n, boot(read(n)[0], r0 if n != "e0035-s1" else rt), "root", [n], True))
        for c in CAND:
            s = [read(m)[0] for m in (c, "rand-" + c, *(f"{c}-s{j}" for j in (1, 2, 3))) if read(m) is not None]
            y = boot(np.mean(s, 0), rt); rows.append(row(f"{c} ({len(s)} seeds)", (y[0], np.sqrt(y[1] ** 2 * 0 + .456 ** 2 / len(s))), "root", [f"{c}-s{j}" for j in (1, 2, 3) if f"{c}-s{j}" in A.ix], True))
        print("\n## Re-encodes, development (against the mean of the root seeds; dials and p0106 against the root they were spliced into)\n", file=out); table(rows, cols, out); stats(rows, cols, out, "Re-encodes, development")
        stats([r for r in rows if "seeds" in r["n"]], cols, out, "loop candidates only")
        luck(A, B, out, F, rt)
    else:
        for sl, part in (("L", "G"), ("TL", "GT")):
            k0 = read("root", sl)[0]; rows = []
            for n in A.ix:
                if n.startswith("x464-") and read(n, sl) is not None: rows.append(row(n, boot(read(n, sl)[0], k0), "root-swj", [n], True, part))
            rows.sort(key=lambda r: r["y"]); print(f"\n## w464's recipes, {sl} (estimates on {part})\n", file=out); table(rows, cols, out); stats(rows, cols, out, f"w464's recipes on {sl}"); stats([r for r in rows if .3 <= abs(r["y"]) <= 1.5], cols, out, "of these 0.3-1.5 %")
    out.close()


if __name__ == "__main__": main()
