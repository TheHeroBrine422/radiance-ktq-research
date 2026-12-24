#!/usr/bin/env python3
"""ana27.py A27DIR W480 OUT.md (CPU) -- step A's marks (PREREG-A.md part A) from dial27.py's U.npz / DW.npz and w480's mix reads (W480/run27/st25/round0, run27lad/probe/25b-*.json when they exist).
The typical document decides (HL of per-document log ratios, tools/eval/typical.py), pooled beside it; the prices themselves are KL sums over the documents."""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "/workspace/radiance-ktq-research/tools/eval")
from typical import hl  # noqa: E402
A, W, om = sys.argv[1:4]; J = lambda p: json.load(open(p)); st = J(f"{W}/run27/st25/state.json")["units"]; w = np.array([u["numel"] for u in st], float); L = np.array([u["layer"] for u in st]); grp = np.array([u["band"] if "-d" in u["band"] else f"{u['band']}-{u['layer'] // 16}" for u in st]); c = J(f"{W}/code27/curve27.json")["curve"]; r = np.vectorize(lambda k: c[f"{k:g}"]); out = open(om, "w"); P = lambda s="": print(s, file=out); rng = np.random.default_rng(498); res = {}
def units(z): ix = {k: i for i, k in enumerate(z["keys"].tolist())}; return np.stack([z["K"][[ix[k] for k in u["keys"]]].sum(0) for u in st])
def loopprice(d, nm):                                      # as the loop prices: half a matrix's own damage per weight (not below 0), half its family x depth quarter's; brought to K 2.5 for the averaging
    d = d / nm; x = d / w; tm = max(d.sum() / w.sum(), 1e-30); o = np.zeros(len(w))
    for g in set(grp): m = grp == g; o[m] = .5 * np.maximum(x[m], 0) + .5 * max(d[m].sum() / w[m].sum(), .1 * tm)
    return o * w * nm
def bylayer(d, nm): d = d / nm; s = np.array([d[L == i].sum() / w[L == i].sum() for i in range(64)]); return np.maximum(s[L], 0) * w * nm
def reads(pat, names): return {m: np.array([d["kl_sum"] for d in J(pat.format(m))["docs"]]) for m in names if os.path.exists(pat.format(m))}
P("# Step A on the 27B: does a pricing pass hold?\n")
for tag, mp, ds, pat in (("U", "mapU", f"{W}/run27/st25/round0/design.json", f"{W}/run27/st25/round0/reads/{{}}.json"), ("DW", "mapDW", f"{W}/data27/design-dw2.json", f"{W}/run27lad/probe/25b-{{}}.json")):
    p = f"{A}/{tag}.npz"
    if not os.path.exists(p): P(f"\n{tag}: no pass yet"); continue
    z = np.load(p, allow_pickle=True); V, kl = units(z), z["kl"]; n = len(kl); m0 = J(f"{W}/data27/{mp}.json"); K0 = np.array([m0[u["name"]] for u in st], float); nm = r(K0); B = rng.integers(0, n, (4000, n)); s = V.sum(0) / 2; q = np.array([V[L // 16 == i].sum(0) for i in range(4)])
    ci = np.percentile(s[B].sum(1) / kl[B].sum(1), [2.5, 97.5]); lr = np.log(np.maximum(s, 1e-9) / kl); th = np.exp(np.percentile([hl(lr[b]) for b in B[:1000]], [2.5, 97.5])); res[tag] = float(np.exp(hl(lr))); P(f"\n## At {tag} ({n} documents, {int(z['tokens'].sum())} tokens, KL a row {kl.sum() / z['rows'].sum():.5f})\n\n- **Half the sum / real KL, typical document {res[tag]:.3f} [{th[0]:.3f}, {th[1]:.3f}]**; pooled {s.sum() / kl.sum():.3f} [{ci[0]:.3f}, {ci[1]:.3f}]\n- Damage by depth quarter {' / '.join(f'{100 * x:.1f}' for x in q.sum(1) / q.sum())} %; units with a negative sum {(V.sum(1) < 0).sum()} of {len(w)}; split halves (even / odd documents) {spearmanr(V[:, ::2].sum(1), V[:, 1::2].sum(1))[0]:.2f}")
    des = J(ds)["mixes"]; R = reads(pat, list(des) + ["C"])
    if "C" not in R or len(R) < 20: P(f"- Known mixes: {len(R)} reads there, not compared yet"); continue
    M = [m for m in des if m in R]; K = np.array([des[m]["K"] for m in M], float); assert len(R["C"]) == n; y = np.array([hl(np.log(R[m] / R["C"])) for m in M]); yp = np.array([np.log(R[m].sum() / R["C"].sum()) for m in M]); f = lambda d: np.log((r(K) / nm) @ d / d.sum()); D = {"loop price (decides)": loopprice(V.sum(1), nm), "each matrix alone": V.sum(1), "one sum a layer": bylayer(V.sum(1), nm), "weights only": w * nm}
    P(f"- Pass and reader on the same documents: KL ratio {kl.sum() / R['C'].sum():.3f}, correlation over documents {np.corrcoef(kl, R['C'])[0, 1]:.4f}\n- Known: {len(M)} mixes, log KL of the typical document against the center, sd {y.std():.4f} (pooled {yp.std():.4f})\n\n| price | rank correlation, typical document | against pooled KL | linear | RMSE | after removing the mean | documents redrawn: rank correlation |\n|---|---|---|---|---|---|---|")
    for k, d in D.items():
        g = f(d); b = []
        for i in B[:300]: v = V[:, i].sum(1); e = {"loop price (decides)": lambda: loopprice(v, nm), "each matrix alone": lambda: v, "one sum a layer": lambda: bylayer(v, nm), "weights only": lambda: w * nm}[k](); b.append(spearmanr(f(e), [hl(np.log(R[m][i] / R["C"][i])) for m in M])[0])
        b = np.percentile(b, [2.5, 97.5]); res[tag, k] = spearmanr(g, y)[0]; res[tag, k, "lo"] = b[0]; P(f"| {k} | {res[tag, k]:.2f} | {spearmanr(g, yp)[0]:.2f} | {np.corrcoef(g, y)[0, 1]:.2f} | {np.sqrt(np.mean((g - y) ** 2)):.4f} | {(g - y).std():.4f} | [{b[0]:.2f}, {b[1]:.2f}] |")
P("\n## Marks\n"); one = all(t in res and .8 <= res[t] <= 1.2 for t in ("U", "DW")); k = ("U", "loop price (decides)"); two = k in res and res[k] >= .85 and res[k] > .79
P(f"1. Sum rule 0.8-1.2 at both points, typical document: **{'pass' if one else 'miss'}** ({', '.join(f'{t} {res[t]:.3f}' for t in ('U', 'DW') if t in res)})\n2. Rank correlation at uniform >= 0.85 and above the old layer sums' 0.79: **{'pass' if two else 'miss'}** ({res.get(k, float('nan')):.2f})"); k = ("DW", "loop price (decides)")
P(f"3. At DW, reported: " + (f"{res[k]:.2f}, lower end {res[k + ('lo',)]:.2f}" if k in res else "w480's reads around DW are not there yet")); P(f"\n**{'incomplete' if not all(t in res for t in ('U', 'DW')) else 'GO' if one and two else 'NO GO'} by the committed rule**"); out.close(); print(open(om).read())
