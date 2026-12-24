#!/usr/bin/env python3
"""step498.py ROUND DIR (no card): one round of the 2B loop started from D1 (PREREG-A.md, part B).  step481.py with quarter steps: menu 2 / 2.25 / 2.5 / 2.75 / 3 / 3.5 / 4 (half steps above 3, no other level exists), sources text / own-tools / own-agent at 60 / 15 / 25 %, each in units of its KL at L0 = D1.
Prices and the sum rule use KL sums; the stops use the typical document (HL of the per-document log ratios to D1, typical.py).
Reads DIR/p<ROUND>-{text,own-tools,own-agent}.npz and p0-*.  Exit 0 = next mix written, 5 = the loop ends (DIR/end.json)."""
import json, math, sys
import numpy as np
from typical import hl, stat
r, D = int(sys.argv[1]), sys.argv[2]; J = json.load(open(f"{D}/price.json")); un = J["units"]; MENU = [2, 2.25, 2.5, 2.75, 3, 3.5, 4]; c0 = {float(k): v for k, v in J["curve"].items()}; ck = sorted(c0); curve = {k: math.exp(np.interp(k, ck, [math.log(c0[x]) for x in ck])) for k in MENU}
MX = json.load(open(f"{D}/mixes.json")); mix = MX["maps"][f"L{r}"]; out = open(f"{D}/rounds.md", "a"); P = lambda s="": print(s, file=out); w = np.array([u["numel"] for u in un], float); L = np.array([u["layer"] for u in un]); grp = np.array([f"{u['role']}-{u['layer'] // 6}" for u in un]); k = np.array([mix[u["name"]] for u in un], float); cap = .25; T = {"text": .6, "own-tools": .15, "own-agent": .25}
def load(n):
    V, kl, s = [], [], []
    for p in T:
        z = np.load(f"{D}/p{n}-{p}.npz", allow_pickle=True); ix = {x: i for i, x in enumerate(z["keys"].tolist())}; V.append(np.stack([z["K"][[ix[x] for x in u["keys"]]].sum(0) for u in un])); kl.append(z["kl"]); s += [p] * len(z["kl"])
    return np.concatenate(V, 1), np.concatenate(kl), np.array(s)
V, kl, src = load(r); _, kl0, s0 = load(0); assert (src == s0).all(); ix = {t: np.nonzero(src == t)[0] for t in T}; rng = np.random.default_rng(498); ratio = {t: kl[i].sum() / kl0[i].sum() for t, i in ix.items()}; score = sum(T[t] * ratio[t] for t in T); ty = {t: stat([kl[i]], [kl0[i]], boots=300) for t, i in ix.items()} if r else {t: dict(hl=0, lo=0, hi=0, excess=0) for t in T}; tscore = 100 * math.expm1(sum(T[t] * math.log1p(ty[t]["hl"] / 100) for t in T))
P(f"\n## Mix L{r}\n\n| | text ({len(ix['text'])}) | own-tools ({len(ix['own-tools'])}) | own-agent ({len(ix['own-agent'])}) | score 60 / 15 / 25 |\n|---|---|---|---|---|\n| **typical document**, real KL against D1, % (the loop's own documents) | " + " | ".join(f"{ty[t]['hl']:+.1f} [{ty[t]['lo']:+.1f}, {ty[t]['hi']:+.1f}]" for t in T) + f" | {tscore:+.2f} |\n| pooled, % | " + " | ".join(f"{100 * (ratio[t] - 1):+.1f}" for t in T) + f" | {100 * (score - 1):+.2f} |\n| half the dial's sum / KL | " + " | ".join(f"{V[:, ix[t]].sum() / 2 / kl[ix[t]].sum():.2f}" for t in T) + " | |")
MX.setdefault("score", {})[f"L{r}"] = score; MX.setdefault("ratio", {})[f"L{r}"] = ratio; MX.setdefault("typical", {})[f"L{r}"] = tscore
if r: P(f"\nPromised for this step, pooled: score {100 * (MX['promise'][f'L{r}'] - 1):+.2f} %; measured {100 * (score / MX['score'][f'L{r - 1}'] - 1):+.2f} %.")
def end(why, last): json.dump({"final": last, "why": why}, open(f"{D}/end.json", "w")); json.dump(MX, open(f"{D}/mixes.json", "w"), indent=0); P(f"\n**The loop ends: {why}. Result: {last}.**"); out.close(); sys.exit(5)
if r:
    bad = [t for t in ("own-tools", "own-agent") if ty[t]["hl"] > 10]
    if bad: end(f"{' and '.join(bad)} more than 10 % above D1", f"L{r - 1}")
    if tscore >= MX["typical"][f"L{r - 1}"]: end("the typical document's score did not fall", f"L{r - 1}")
if r == 3: end("three rounds done", "L3")
rho = lambda a, b: curve[b] / curve[a]; norm = np.array([curve[x] for x in k])
def price(I):
    d = sum(T[t] * V[:, i].sum(1) / V[:, i].sum() * kl[i].sum() / kl0[i].sum() for t, i in I.items()) / norm; x = d / w; tm = max(d.sum() / w.sum(), 1e-30); o = np.zeros(len(un))
    for g in set(grp): m = grp == g; o[m] = .5 * np.maximum(x[m], 0) + .5 * max(d[m].sum() / w[m].sum(), .1 * tm)
    return o * w * norm
nx = lambda x, s: MENU[MENU.index(x) + s] if 0 <= MENU.index(x) + s < len(MENU) else np.nan
d = price(ix); Bs = np.stack([price({t: i[rng.integers(0, len(i), len(i))] for t, i in ix.items()}) for _ in range(500)]); up, dn = np.array([nx(x, 1) for x in k]), np.array([nx(x, -1) for x in k]); hu, hd = up - k, k - dn
ru, rd = (np.array([rho(a, b) if b == b else np.nan for a, b in zip(k, q)]) for q in (up, dn)); gain, loss = (1 - ru) / hu / w, (rd - 1) / hd / w     # fall / rise of the damage per weight and bit
def balance(x): f = lambda l: (w * hu)[np.nan_to_num(x * gain, nan=-1) > l].sum() - (w * hd)[np.nan_to_num(x * loss, nan=np.inf) < l].sum(); g = np.geomspace(1e-14, 1e-4, 4000); return g[int(np.argmin([abs(f(l)) for l in g]))]
lam = balance(d); okU = (np.nan_to_num(np.percentile(Bs * gain, 5, axis=0), nan=-1) > lam) & (k < 4); okD = (np.nan_to_num(np.percentile(Bs * loss, 95, axis=0), nan=np.inf) < lam) & (k > 2); dam = np.log2(d / w); sp = lambda q: math.sqrt(np.average((q - np.average(q, weights=w)) ** 2, weights=w))
P(f"\nMarginals (damage per weight, log2): spread {sp(dam):.2f}; by depth quarter " + " / ".join(f"{np.average(dam[L // 6 == q], weights=w[L // 6 == q]) - np.average(dam, weights=w):+.2f}" for q in range(4)) + f". Units that may go up {okU.sum()}, down {okD.sum()} (clear of the document noise).")
g0 = math.gcd(*[int(x) // 16 for x in w]); S = (w / 16 / g0).round().astype(int)
def solve(mu):
    lim = int(2 * S.sum() * cap) + 1; N = 2 * lim + 1; best = np.full(N, np.inf); best[lim] = 0; bp = []
    for i in range(len(un)):
        new = best.copy(); b = np.zeros(N, np.int8)
        for s, ok, dl, h in ((1, okU[i], d[i] * (ru[i] - 1) if okU[i] else 0, hu[i]), (-1, okD[i], d[i] * (rd[i] - 1) if okD[i] else 0, hd[i])):
            if not ok: continue
            sh = np.full(N, np.inf); c = s * S[i] * round(4 * h)
            if abs(c) >= N: continue
            if c > 0: sh[c:] = best[:N - c]
            else: sh[:c] = best[-c:]
            sh = sh + dl + mu * w[i]; m = sh < new; new[m] = sh[m]; b[m] = s
        best = new; bp.append(b)
    n, mv = lim, np.zeros(len(un), int)
    for i in range(len(un) - 1, -1, -1): mv[i] = bp[i][n]; n -= mv[i] * S[i] * (round(4 * hu[i]) if mv[i] > 0 else round(4 * hd[i]) if mv[i] < 0 else 0)
    assert n == lim; return mv
lo, hi = 0.0, float(np.nanmax(np.abs(d * gain))); mv = solve(0.0)
if w[mv != 0].sum() > cap * w.sum():
    for _ in range(18):
        mu = (lo + hi) / 2; q = solve(mu)
        if w[q != 0].sum() > cap * w.sum(): lo = mu
        else: hi, mv = mu, q
if not mv.any(): end("no move is clear of the document noise", f"L{r}")
nk = np.where(mv > 0, up, np.where(mv < 0, dn, k)); assert (nk * w).sum() == (k * w).sum() and set(nk) <= set(MENU); dl = float((d * np.array([rho(a, b) - 1 for a, b in zip(k, nk)])).sum()); MX["maps"][f"L{r + 1}"] = {u["name"]: float(x) for u, x in zip(un, nk)}; MX.setdefault("promise", {})[f"L{r + 1}"] = 1 + dl / score; json.dump(MX, open(f"{D}/mixes.json", "w"), indent=0)
P(f"\nMoves to L{r + 1}: {100 * w[mv > 0].sum() / w.sum():.0f} % of the weights up, {100 * w[mv < 0].sum() / w.sum():.0f} % down; promised score {100 * dl / score:+.2f} %. Mean K by depth quarter " + " / ".join(f"{np.average(nk[L // 6 == q], weights=w[L // 6 == q]):.2f}" for q in range(4)) + "; by family " + ", ".join(f"{f} {np.average(nk[m], weights=w[m]):.2f}" for f in sorted({u['role'] for u in un}) for m in [np.array([u['role'] == f for u in un])]) + "."); out.close()
