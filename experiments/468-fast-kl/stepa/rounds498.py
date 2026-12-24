#!/usr/bin/env python3
"""rounds498.py N2BDIR W480_CURVE_AND_PRICE.json (= N2BDIR/price.json) (VM, no card): the 2B loop from D1, round by round.
1. fresh slice JT, end map L3 against D1, two draws: top-1 and p99 / p99.9 beside judge498.py's table.  2. the loop's own (fit) documents, one draw: every round against D1 and against the round before (typical, pooled, tails; top-1 is not stored there).
3. on paper, exploratory: the one-jump map from round 0's prices alone (no step limit, no fixed cost), priced by round 0's, 1's and 2's passes, beside L1-L3."""
import json, math, sys
import numpy as np
sys.path.insert(0, "/workspace/radiance-ktq-research/tools/eval")
from typical import stat  # noqa: E402
D = sys.argv[1]; J = json.load(open(f"{D}/price.json")); un = J["units"]; w = np.array([u["numel"] for u in un], float); L = np.array([u["layer"] for u in un]); grp = np.array([f"{u['role']}-{u['layer'] // 6}" for u in un]); MX = json.load(open(f"{D}/mixes.json")); M = [np.array([MX["maps"][f"L{r}"][u["name"]] for u in un]) for r in range(4)]; T = {"text": .6, "own-tools": .15, "own-agent": .25}
ci = lambda v: np.percentile(v, [2.5, 97.5], axis=0); I = dict(np.load(f"{D}/pos/index.npz", allow_pickle=True)); Z = {a: dict(np.load(f"{D}/pos/{a}.npz")) for a in ("D1-a", "D1-b", "N-a", "N-b")}; n = len(I["part"]); st = np.concatenate([[0], np.cumsum(np.bincount(I["doc"], minlength=n))]); rng = np.random.default_rng(498); assert (np.diff(I["doc"]) >= 0).all()
print("## Fresh slice, L3 against D1, mean of two draws\n\n| | top-1 agreement D1 / L3 % | change in points [95 %] | p99 change % [95 %] | p99.9 change % [95 %] |\n|---|---|---|---|---|")
for g in T:
    i = np.nonzero(I["part"] == g)[0]; rw = np.diff(st).astype(float); t = {a: np.bincount(I["doc"], z["same"].astype(float), n) for a, z in Z.items()}; d = (t["N-a"] + t["N-b"] - t["D1-a"] - t["D1-b"]) / 2; B = i[rng.integers(0, len(i), (300, len(i)))]
    q = lambda j: np.mean([np.log(np.percentile(np.concatenate([Z[f"N-{x}"]["kl"][st[k]:st[k + 1]] for k in j]), (99, 99.9)) / np.percentile(np.concatenate([Z[f"D1-{x}"]["kl"][st[k]:st[k + 1]] for k in j]), (99, 99.9))) for x in "ab"], 0); p = 100 * np.expm1(q(i)); c = 100 * np.expm1(ci(np.array([q(j) for j in B]))); e = ci(100 * d[B].sum(1) / rw[B].sum(1)); A = lambda m: 100 * (t[f"{m}-a"][i].sum() + t[f"{m}-b"][i].sum()) / 2 / rw[i].sum()
    print(f"| {g} ({len(i)}) | {A('D1'):.2f} / {A('N'):.2f} | {100 * d[i].sum() / rw[i].sum():+.2f} [{e[0]:+.2f}, {e[1]:+.2f}] | {p[0]:+.1f} [{c[0][0]:+.1f}, {c[1][0]:+.1f}] | {p[1]:+.1f} [{c[0][1]:+.1f}, {c[1][1]:+.1f}] |")
P = {(r, g): dict(np.load(f"{D}/p{r}-{g}.npz", allow_pickle=True)) for r in range(4) for g in T}
print("\n## The loop's own documents (fit data), one draw\n\n| | " + " | ".join(f"{g} ({len(P[0, g]['kl'])})" for g in T) + " | text p99 / p99.9 % | weights moved % |\n|---|---|---|---|---|---|")
for a, b in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 2)):
    o = []
    for g in T: s = stat([P[a, g]["kl"]], [P[b, g]["kl"]]); o.append(f"{s['hl']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}] / {s['pooled']:+.1f}")
    x = np.percentile(P[a, "text"]["klpos"], (99, 99.9)) / np.percentile(P[b, "text"]["klpos"], (99, 99.9)) - 1; print(f"| L{a} / {'D1' if b == 0 else f'L{b}'} | " + " | ".join(o) + f" | {100 * x[0]:+.1f} / {100 * x[1]:+.1f} | {100 * w[M[a] != M[b]].sum() / w.sum():.0f} |")
c0 = {float(k): v for k, v in J["curve"].items()}; ck = sorted(c0); MENU = [2, 2.25, 2.5, 2.75, 3, 3.5, 4]; cv = lambda k: np.exp(np.interp(k, ck, [math.log(c0[x]) for x in ck]))
def dam(r):                                                   # score-weighted damage at K 2.5, not smoothed
    o = np.zeros(len(un))
    for g, t in T.items(): z = P[r, g]; ix = {k: i for i, k in enumerate(z["keys"].tolist())}; v = np.array([z["K"][[ix[k] for k in u["keys"]]].sum() for u in un]); o += t * v / v.sum() * z["kl"].sum() / P[0, g]["kl"].sum()
    return o / cv(M[r])
def smooth(e): x = e / w; tm = e.sum() / w.sum(); o = np.zeros(len(w)); [o.__setitem__(grp == g, .5 * np.maximum(x[grp == g], 0) + .5 * max(e[grp == g].sum() / w[grp == g].sum(), .1 * tm)) for g in set(grp)]; return o * w
S = (w / math.gcd(*map(int, w))).round().astype(int); q4 = [round((k - 2) * 4) for k in MENU]; N = int(round(((M[0] - 2) * 4 * S).sum()))
def knap(e):
    best = np.full(N + 1, np.inf); best[0] = 0; bp = []; c = cv(np.array(MENU))
    for i in range(len(un)):
        new, b = np.full(N + 1, np.inf), np.zeros(N + 1, np.int8)
        for j, x in enumerate(q4):
            o = x * S[i]
            if o <= N: v = best[:N + 1 - o] + e[i] * c[j]; m = v < new[o:]; new[o:][m] = v[m]; b[o:][m] = j
        best = new; bp.append(b)
    t, o = N, np.zeros(len(un))
    for i in range(len(un) - 1, -1, -1): j = int(bp[i][t]); o[i] = MENU[j]; t -= q4[j] * S[i]
    return o
E = [dam(r) for r in range(3)]; jump = knap(smooth(E[0])); assert (jump * w).sum() == (M[0] * w).sum(); f = lambda k, r: 100 * (E[r] @ (cv(k) - cv(M[0])) / (E[r] @ cv(M[0])))
print("\n## On paper: score against D1, %, priced by the pass at D1 / L1 / L2\n\n| map | priced at D1 | at L1 | at L2 | weights off D1 % | off L3 % |\n|---|---|---|---|---|---|")
for nm, k in (("L1", M[1]), ("L2", M[2]), ("L3", M[3]), ("one jump from the pass at D1", jump), ("one jump from the pass at L1", knap(smooth(E[1]))), ("one jump from the pass at L2", knap(smooth(E[2])))): print(f"| {nm} | " + " | ".join(f"{f(k, r):+.1f}" for r in range(3)) + f" | {100 * w[k != M[0]].sum() / w.sum():.0f} | {100 * w[k != M[3]].sum() / w.sum():.0f} |")
