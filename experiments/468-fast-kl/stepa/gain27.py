#!/usr/bin/env python3
"""gain27.py A27DIR W480 SHIP-2.50.json OUT.md (CPU, no card) -- after step A's marks, exploratory: what could a loop still gain over DW on the 27B, by the prices measured at DW (text only)?
Rounds are simulated with step498.py's rules (quarter steps on the store's menu 2-4, <= 25 % of the weights, exact bytes, noise gate), later rounds on the same prices moved by the rate curve.  Every gain twice: in sample, and cross-fitted (moves chosen on a random half of the documents, priced on the other half).
Calibration: maps whose real KL is known (dj text, 300 documents; one encode), predicted from the prices at uniform and at DW.  Damage by unit kind at both points against DW's own fit."""
import json, math, sys
import numpy as np
sys.path[:0] = ["/workspace/radiance-ktq-research/tools/eval"]
from typical import hl, stat  # noqa: E402
A, W, ship, om = sys.argv[1:5]; J = lambda p: json.load(open(p)); st = J(f"{W}/run27/st25/state.json")["units"]; N = [u["name"] for u in st]; w = np.array([u["numel"] for u in st], float); L = np.array([u["layer"] for u in st]); fam = np.array([u["role"] for u in st]); grp = np.array([f"{u['role']}-{u['layer'] // 16}" for u in st]); c0 = {float(k): v for k, v in J(f"{W}/code27/curve27.json")["curve"].items()}; MENU = sorted(c0); out = open(om, "w"); P = lambda s="": print(s, file=out)
def cv(k): ks = np.array(MENU); ls = np.log([c0[x] for x in MENU]); k = np.asarray(k, float); return np.exp(np.where(k < 2, ls[0] + (2 - k) * (ls[0] - ls[2]) / .5, np.where(k > 4, ls[-1] + (k - 4) * (ls[-1] - ls[-3]) / .5, np.interp(k, ks, ls))))      # below 2 / above 4: the end slope goes on
def load(t): z = np.load(f"{A}/{t}.npz", allow_pickle=True); ix = {k: i for i, k in enumerate(z["keys"].tolist())}; return np.stack([z["K"][[ix[k] for k in u["keys"]]].sum(0) for u in st]) / 2, z["kl"]
V, KL = load("DW"); VU, KU = load("U"); vec = lambda m: np.array([m[n] for n in N], float); mp = J(f"{W}/run27/maps-2.50.json"); M = {k[:-5]: vec(v) for k, v in mp.items()}; M["V1"] = vec(J(ship)); M["DWmix"] = vec(J(f"{W}/run27mix/maps.json").get("DWmix-2.50") or J(f"{W}/run27mix/maps.json")["DWmix"]) if any("DWmix" in k for k in J(f"{W}/run27mix/maps.json")) else M["DW"]; K0 = M["DW"]; assert (vec(J(f"{W}/data27/mapDW.json")) == K0).all(); rng = np.random.default_rng(498)
def smooth(s, nm):
    d = s / nm; x = d / w; tm = max(d.sum() / w.sum(), 1e-30); o = np.zeros(len(w))
    for g in set(grp): m = grp == g; o[m] = .5 * np.maximum(x[m], 0) + .5 * max(d[m].sum() / w[m].sum(), .1 * tm)
    return o * w                                                               # damage at K 2.5
S = (w / math.gcd(*map(int, w))).round().astype(int); IX = {k: i for i, k in enumerate(MENU)}
def step(e, E, k, cap=.25):
    """one round: damages e at K 2.5 (E: bootstrap copies for the gate) -> new rates"""
    i = np.array([IX[x] for x in k]); up = np.array([MENU[j + 1] if j + 1 < len(MENU) else np.nan for j in i]); dn = np.array([MENU[j - 1] if j else np.nan for j in i]); cu, cd, c = cv(np.nan_to_num(up, nan=4)), cv(np.nan_to_num(dn, nan=2)), cv(k); gn, ls = (c - cu) / w, (cd - c) / w; gu, gd = ~np.isnan(up), ~np.isnan(dn)
    f = lambda l: w[gu & (e * gn > l)].sum() - w[gd & (e * ls < l)].sum(); g = np.geomspace(1e-16, 1e-6, 3000) * e.sum(); lam = g[int(np.argmin([abs(f(l)) for l in g]))]; oU, oD = gu & (np.percentile(E * gn, 5, axis=0) > lam), gd & (np.percentile(E * ls, 95, axis=0) < lam)
    def solve(mu):
        lim = int(S.sum() * cap) + 1; n = 2 * lim + 1; best = np.full(n, np.inf); best[lim] = 0; bp = []
        for q in range(len(w)):
            new = best.copy(); b = np.zeros(n, np.int8)
            for s, ok, dl in ((1, oU[q], -e[q] * gn[q] * w[q]), (-1, oD[q], e[q] * ls[q] * w[q])):
                if not ok: continue
                sh = np.full(n, np.inf); x = s * S[q]
                if x > 0: sh[x:] = best[:n - x]
                else: sh[:x] = best[-x:]
                sh = sh + dl + mu * w[q]; m = sh < new; new[m] = sh[m]; b[m] = s
            best = new; bp.append(b)
        t, mv = lim, np.zeros(len(w), int)
        for q in range(len(w) - 1, -1, -1): mv[q] = bp[q][t]; t -= mv[q] * S[q]
        return mv
    lo, hi = 0.0, float((e * gn).max()); mv = solve(0.0)
    if w[mv != 0].sum() > cap * w.sum():
        for _ in range(12):
            mu = (lo + hi) / 2; q = solve(mu)
            if w[q != 0].sum() > cap * w.sum(): lo = mu
            else: hi, mv = mu, q
    return np.where(mv > 0, up, np.where(mv < 0, dn, k))
def rounds(X, n=3, docs=None, gate=True):
    """docs: the noise gate as if there were so many documents; gate=False: no noise gate"""
    e = smooth(X.sum(1), cv(K0)); B = X.shape[1]; E = np.stack([smooth(X[:, rng.integers(0, B, docs or B)].sum(1), cv(K0)) for _ in range(200)]) * (1 if docs is None else B / docs) if gate else e[None]; k, o = K0.copy(), []
    for _ in range(n): k = step(e, E, k); o.append(k)
    return o
rel = lambda X, k, b=K0: X.T @ (cv(k) / cv(b) - 1) / X.sum(0)                      # per document: change of KL, share of its KL
pool = lambda X, k, b=K0: float((X.sum(1) @ (cv(k) / cv(b) - 1)) / X.sum())
pc = lambda x: f"{100 * x:+.2f}"
P("# What could a loop still gain over DW on the 27B? (exploratory, after the marks; text only)\n\n## Known maps, predicted from the prices (additive), text of w480's slice dj (300 documents, one encode)\n\n| change | from uniform's prices | from DW's prices | real KL, typical % [95 %] | pooled % |\n|---|---|---|---|---|")
R = {a: J(f"{W}/run27mix/judge/{a}.json")["docs"] for a in ("U", "S", "DW", "DWmix")}; src = [d["source"] for d in R["U"]]; bad = ("glaive", "hermes", "when2call", "swe", "thomasmustier", "champ", "Infa", "Alin", "nemotron", "armand", "trace"); tx = np.array([i for i, s in enumerate(src) if not s.startswith(bad)]); r = {a: np.array([d["kl_sum"] for d in v])[tx] for a, v in R.items()}
for a, b in (("DW", "U"), ("S", "U"), ("S", "DW"), ("V1", "DW")):
    q = stat([r[a]], [r[b]]) if a in r else None; pu = (1 + pool(VU, M[a], M["U"])) / (1 + pool(VU, M[b], M["U"])) - 1; pd = (1 + pool(V, M[a])) / (1 + pool(V, M[b])) - 1; P(f"| {a} / {b} | {pc(pu)} | {pc(pd)} | " + (f"{q['hl']:+.1f} [{q['lo']:+.1f}, {q['hi']:+.1f}] | {q['pooled']:+.1f} |" if q else "not read | |"))
P(f"\n(documents: {len(tx)})\n\n## Simulated loop from DW\n\n| after round | weights off DW, % | promised, in sample % | cross-fitted % [sd over splits] | the same, typical document |\n|---|---|---|---|---|")
full = rounds(V); cf = []; n = V.shape[1]
for _ in range(20):
    p = rng.permutation(n); a, b = p[: n // 2], p[n // 2:]
    for x, y in ((a, b), (b, a)): cf.append([(pool(V[:, y], k), hl(rel(V[:, y], k))) for k in rounds(V[:, x])])
cf = np.array(cf)
for i, k in enumerate(full): P(f"| {i + 1} | {100 * w[k != K0].sum() / w.sum():.0f} | {pc(pool(V, k))} | {pc(cf[:, i, 0].mean())} [{100 * cf[:, i, 0].std():.2f}] | {pc(cf[:, i, 1].mean())} |")
bx = np.array([pool(V[:, i], full[-1]) for i in rng.integers(0, n, (4000, n))]); P(f"\nRound 3's map, documents redrawn (moves fixed, in sample): [{pc(np.percentile(bx, 2.5))}, {pc(np.percentile(bx, 97.5))}] %")
XU = VU / cv(M["U"])[:, None]; tr = lambda k: float(XU.sum(1) @ (cv(k) - cv(K0)) / (XU.sum(1) @ cv(K0)))      # the same change from DW, priced by the uniform pass (other documents, other codes)
P("\n## The same loop with a looser gate, and priced by the uniform pass (65 other documents, other codes)\n\n| noise gate | weights off DW, % (rounds 1 / 2 / 3) | in sample, round 3 % | cross-fitted, round 3 % [sd] | **by the uniform pass, rounds 1 / 2 / 3 %** |\n|---|---|---|---|---|")
for nm, kw in (("52 documents (what step A has)", {}), ("as with 223 documents (step B's plan)", {"docs": 223}), ("none", {"gate": False})):
    f = rounds(V, **kw); o = []
    for _ in range(8):
        p = rng.permutation(n); a, b = p[: n // 2], p[n // 2:]; o += [pool(V[:, y], rounds(V[:, x], **(kw if "docs" not in kw else {"docs": 112}))[-1]) for x, y in ((a, b), (b, a))]
    P(f"| {nm} | " + " / ".join(f"{100 * w[k != K0].sum() / w.sum():.0f}" for k in f) + f" | {pc(pool(V, f[-1]))} | {pc(np.mean(o))} [{100 * np.std(o):.2f}] | **" + " / ".join(pc(tr(k)) for k in f) + "** |")
# far optimum: exact knapsack on the whole menu
def knap(e):
    q = [round((k - 2) * 4) for k in MENU]; T = round((K0 @ w / w.sum() - 2) * 4 * S.sum()); best = np.full(T + 1, np.inf); best[0] = 0; bp = np.zeros((len(w), T + 1), np.int8); c = cv(MENU)
    for i in range(len(w)):
        new = np.full(T + 1, np.inf)
        for j, x in enumerate(q):
            o = x * S[i]
            if o > T: break
            v = best[:T + 1 - o] + e[i] * c[j]; m = v < new[o:]; new[o:][m] = v[m]; bp[i, o:][m] = j
        best = new
    t = int(np.argmin(np.where(np.arange(T + 1) >= T - 40, best, np.inf))); o = np.zeros(len(w))
    for i in range(len(w) - 1, -1, -1): j = int(bp[i, t]); o[i] = MENU[j]; t -= q[j] * S[i]
    return o
ko = knap(smooth(V.sum(1), cv(K0))); fo = []
for _ in range(10):
    p = rng.permutation(n); a, b = p[: n // 2], p[n // 2:]; fo += [pool(V[:, y], knap(smooth(V[:, x].sum(1), cv(K0)))) for x, y in ((a, b), (b, a))]
P(f"\nBest map on the whole menu by these prices, no step limit: {pc(pool(V, ko))} % in sample, {pc(np.mean(fo))} % cross-fitted [{100 * np.std(fo):.2f}]; {100 * w[ko != K0].sum() / w.sum():.0f} % of the weights off DW; the same map by the uniform pass: {pc(tr(ko))} %")
F = np.where((fam == "ffn_gate_up") & (L >= 48), .77, 1.0); Vc = V * F[:, None]; XC = XU * F[:, None]; tc = lambda k: float(XC.sum(1) @ (cv(k) - cv(K0)) / (XC.sum(1) @ cv(K0))); g1, g2 = rounds(V, docs=223), rounds(Vc, docs=223)
P("\n## Sensitivity: gate + up in layers 48-63 priced at 0.77 (kinds27.py; found on w480's mixes around DW, so not independent)\n\n| map against DW | prices as they are: DW pass / uniform pass % | with the correction: DW pass / uniform pass % |\n|---|---|---|")
for nm, k in (("S (real -0.5 [-1.8, +1.0])", M["S"]), ("V1, real eighths", M["V1"]), ("loop, 3 rounds, gate as with 223 documents", g1[-1]), ("the same loop on corrected prices", g2[-1])): P(f"| {nm} | {pc(pool(V, k))} / {pc(tr(k))} | {pc(pool(Vc, k))} / {pc(tc(k))} |")
P("\nLoop with 223 documents, moves in bits a weight, layers 0-15 / 16-31 / 32-47 / 48-63: " + "; ".join(f"{f} " + " / ".join(f"{np.average((g1[-1] - K0)[(fam == f) & (L // 16 == q)], weights=w[(fam == f) & (L // 16 == q)]):+.2f}" for q in range(4)) for f in sorted(set(fam))))
P("\n## Damage by kind and depth quarter, % of the total, brought to K 2.5: prices at uniform / at DW / DW's fit; and the first round's move (bits a weight)\n\n| kind | layers 0-15 | 16-31 | 32-47 | 48-63 | round 1-3 moves |\n|---|---|---|---|---|---|"); dm = vec(J(f"{W}/data27/damage-round1.json")["map"]); a, b, d = VU.sum(1), V.sum(1) / cv(K0), dm; a, b, d = a / a.sum(), b / b.sum(), d / d.sum()
for f in sorted(set(fam)): P(f"| {f} | " + " | ".join(" / ".join(f"{100 * x[(fam == f) & (L // 16 == q)].sum():.1f}" for x in (a, b, d)) for q in range(4)) + " | " + " / ".join(f"{np.average((full[-1] - K0)[(fam == f) & (L // 16 == q)], weights=w[(fam == f) & (L // 16 == q)]):+.2f}" for q in range(4)) + " |")
out.close(); print(open(om).read())
