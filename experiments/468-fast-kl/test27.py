#!/usr/bin/env python3
"""27B test (PREREG.md, "27B test, frozen codes"), VM.
  test27.py predict AGGDIR OUT.json OUT.md                     predictions of every change from all finished parts (P* = text, T1 = tool calls); opens no KL
  test27.py compare OUT.json BASE.json CAT.json READS OUT.md   against the stored reads (READS = /var/tmp/ktqar-pe); text = klF without tools / agentic, tools = klF + klT tool documents"""
import glob, json, os, sys
import numpy as np
BLIND = ("r0067", "r13g00"); FORMS = {"D2win": "Q_win", "D2doc": "Q_doc", "D2": "Q_coh", "D2diag": "Q_diag", "D1": None}; NB = 4000


def rho(x, y):
    from scipy.stats import rankdata
    x, y = rankdata(x), rankdata(y); return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else 0.0


def load(d, tools):
    """names, {form: [change, document]}, point KL per document, category"""
    ps = sorted(p for p in glob.glob(f"{d}/*.npz") if os.path.basename(p).startswith("T" if tools else "P")); Z = [dict(np.load(p)) for p in ps]
    if not Z: return None
    nm = [n for n in Z[0]["names"].tolist() if n != "__point"]; ix = [[z["names"].tolist().index(n) for n in nm] for z in Z]; cat = lambda f: np.concatenate([f(z, i) for z, i in zip(Z, ix)], -1)
    return nm, {k: cat(lambda z, i: z["D1"][i].sum(1) + (z[q][i] if q else 0)) for k, q in FORMS.items()}, np.concatenate([z["point_kl"] for z in Z]), np.concatenate([z["rows"] for z in Z]), [os.path.basename(p)[:-4] for p in ps], np.concatenate([z["category"] for z in Z])


def predict(d, oj, om):
    out = open(om, "w"); J = {}
    for tools in (False, True):
        L = load(d, tools)
        if L is None: continue
        nm, Q, k, rows, ps, cat = L; rng = np.random.default_rng(4810); B = rng.integers(0, len(k), (NB, len(k))); t = "tools" if tools else "text"; J[t] = {"parts": ps, "docs": len(k), "scored": int(rows.sum()), "point_kl": float(k.sum() / rows.sum())}
        print(f"\n## {t}: parts {', '.join(ps)}; {len(k)} documents, {int(rows.sum())} scored rows; root KL there {k.sum() / rows.sum():.4f}\n\n| change |" + "".join(f" {f} |" for f in Q) + " D2win, odd / even documents | D2doc, odd / even |\n|---|" + "---|" * (len(Q) + 2), file=out); H = {f: [] for f in Q}
        for i, n in enumerate(nm):
            J[t][n] = {}
            for f, v in Q.items(): b = 100 * v[i][B].sum(1) / k[B].sum(1); h = [100 * v[i][s::2].sum() / k[s::2].sum() for s in (0, 1)]; H[f].append(h); J[t][n][f] = [100 * float(v[i].sum() / k.sum()), float(b.std()), *h]
            print(f"| {n} |" + "".join(f" {J[t][n][f][0]:+.2f} ± {J[t][n][f][1]:.2f} |" for f in Q) + "".join(" {:+.2f} / {:+.2f} |".format(*J[t][n][f][2:]) for f in ("D2win", "D2doc")), file=out)
        print("\nSplit halves over the changes: " + "; ".join(f"{f} correlation {np.corrcoef(np.array(H[f]).T)[0, 1]:.2f}, RMS difference {np.sqrt(((np.array(H[f])[:, 0] - np.array(H[f])[:, 1]) ** 2).mean()):.2f} %" for f in ("D2win", "D2doc")), file=out)
        np.savez(oj.replace(".json", f"-{t}.npz"), names=np.array(nm), k=k, **Q)
    json.dump(J, open(oj, "w"), indent=0); out.close(); print(open(om).read())


def rd(R, n, sl):
    for p in (f"{R}/reads27/{n}/eval-{sl}.json", f"{R}/reads27-w460/{n}/eval-{sl}.json"):
        if os.path.exists(p): return {d["i"]: d["kl_sum"] for d in json.load(open(p))["docs"]}
    return None


def compare(oj, bj, cj, R, om):
    C = json.load(open(cj)); E = json.load(open(bj)); e = lambda n: np.sum(list(E[n].values()), 0); e0 = e("root"); out = open(om, "w"); w = lambda s: print(s, file=out)
    for t in ("text", "tools"):
        p = oj.replace(".json", f"-{t}.npz")
        if not os.path.exists(p): w(f"\n## {t}: no gradient documents finished"); continue
        z = np.load(p); nm = z["names"].tolist(); k = z["k"]; is_ = (lambda c: c == "tools") if t == "tools" else (lambda c: c not in ("tools", "agentic") and "agentic" not in c); T = {}
        for n in nm:
            r0, r1 = {}, {}
            for sl in ("klF", "klT") if t == "tools" else ("klF",):
                a, b = rd(R, "root", sl), rd(R, n, sl)
                if b is None: r1 = None; break
                r0.update({f"{sl}{i}": v for i, v in a.items() if is_(C[str(i)][0])}); r1.update({f"{sl}{i}": v for i, v in b.items() if is_(C[str(i)][0])})
            if r1: T[n] = (np.array([r0[i] for i in r0]), np.array([r1[i] for i in r0]))
        N = [n for n in nm if n in T]; miss = [n for n in nm if n not in T]; rng = np.random.default_rng(4811)
        if not N: w(f"\n## {t}: no reads"); continue
        K0 = T[N[0]][0]; assert all(np.array_equal(T[n][0], K0) for n in N); Y = np.array([T[n][1] - K0 for n in N]); y = 100 * Y.sum(1) / K0.sum(); ix = rng.integers(0, len(K0), (NB, len(K0))); yb = 100 * Y[:, ix].sum(2) / K0[ix].sum(1); se = yb.std(1); ig = rng.integers(0, len(k), (NB, len(k))); X, XB = {}, {}
        for f in FORMS: v = z[f][[nm.index(n) for n in N]]; X[f] = 100 * v.sum(1) / k.sum(); XB[f] = 100 * v[:, ig].sum(2) / k[ig].sum(1)
        E1 = np.array([100 * (e(n) / e0 - 1) for n in N]); bs = "E_in + E_out"; X[bs] = .288 * E1[:, 0] + 1.091 * E1[:, 1]; XB[bs] = np.repeat(X[bs][:, None], NB, 1)
        w(f"\n## {t}: KL on {len(K0)} documents, estimates on {len(k)}; without a read: {', '.join(miss) or 'none'}\n\n| change | blind | KL % |" + "".join(f" {f} |" for f in X) + "\n|---|---|---|" + "---|" * len(X))
        for i in sorted(range(len(N)), key=lambda i: (N[i] not in BLIND, y[i])): w(f"| {N[i]} | {'**blind**' if N[i] in BLIND else 'no'} | {y[i]:+.2f} ± {se[i]:.2f} |" + "".join(f" {X[f][i]:+.2f} ± {XB[f][i].std():.2f} |" for f in X))
        for title, sel in (("all changes", [True] * len(N)), ("not blind", [n not in BLIND for n in N]), ("|KL| 0.3-1.5 %", (abs(y) >= .3) & (abs(y) <= 1.5))):
            q = np.nonzero(np.array(sel))[0]
            if len(q) < 4: w(f"\n{title}: only {len(q)}"); continue
            pk = q[rng.integers(0, len(q), (NB, len(q)))]; b = np.arange(NB); rm = lambda a, c: float(np.sqrt(((a - c) ** 2).mean())); big = q[(abs(y[q]) >= 1) & (abs(y[q]) >= 3 * se[q])]; S = {f: np.array([rho(XB[f][pk[j], j], yb[pk[j], j]) for j in b]) for f in X}
            w(f"\n**{t}, {title}** ({len(q)}); no change: RMSE {rm(0, y[q]):.2f} %\n\n| estimate | RMSE % | / baseline's | slope [95 %] | Spearman | above the baseline's | wrong sign, KL >= 1 % and 3 SE |\n|---|---|---|---|---|---|---|")
            for f in X: sl = [(XB[f][pk[j], j] * yb[pk[j], j]).sum() / max((XB[f][pk[j], j] ** 2).sum(), 1e-12) for j in b]; w(f"| {f} | {rm(X[f][q], y[q]):.2f} | {rm(X[f][q], y[q]) / rm(X[bs][q], y[q]):.2f} | {(X[f][q] * y[q]).sum() / (X[f][q] ** 2).sum():.2f} [{np.percentile(sl, 2.5):.2f}, {np.percentile(sl, 97.5):.2f}] | {rho(X[f][q], y[q]):.2f} | {100 * np.mean(S[f] > S[bs]):.1f} % | {int((np.sign(X[f][big]) != np.sign(y[big])).sum())} of {len(big)} |")
    out.close(); print(open(om).read())


if __name__ == "__main__": {"predict": predict, "compare": compare}[sys.argv[1]](*sys.argv[2:])
