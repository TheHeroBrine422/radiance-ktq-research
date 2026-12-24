#!/usr/bin/env python3
"""step481.py ROUND DIR (no card): one round of the equalizing loop (PREREG-LOOP.md).  Reads DIR/p<ROUND>-{text,tools,agentic}.npz (dial2c.py at mix ROUND) and DIR/p0-*, DIR/price.json, DIR/mixes.json; checks the stop rules on mix ROUND's real KL, prices, and writes mix ROUND+1.
Exit 0 = next mix written, 4 = hermes or glaive above +10 %: DIR/b<ROUND>-tools.npz and b0-tools.npz (second encodes of this mix and of uniform) are needed before that counts, 5 = the loop ends (DIR/end.json: the last mix that passed and why).  Appends to DIR/rounds.md"""
import json, math, os, sys
import numpy as np
r, D = int(sys.argv[1]), sys.argv[2]; J = json.load(open(f"{D}/price.json")); un = J["units"]; curve = {float(k): v for k, v in J["curve"].items()}; MX = json.load(open(f"{D}/mixes.json")); mix = MX["maps"][f"L{r}"]; out = open(f"{D}/rounds.md", "a"); P = lambda s="": print(s, file=out)
MENU = [2, 2.5, 3, 3.5, 4]; w = np.array([u["numel"] for u in un], float); L = np.array([u["layer"] for u in un]); grp = np.array([f"{u['role']}-{u['layer'] // 6}" for u in un]); k = np.array([mix[u["name"]] for u in un], float); cap = .25
def load(n):
    V, kl, s = [], [], []
    for p in ("text", "tools", "agentic"):
        z = np.load(f"{D}/p{n}-{p}.npz", allow_pickle=True); ix = {x: i for i, x in enumerate(z["keys"].tolist())}; V.append(np.stack([z["K"][[ix[x] for x in u["keys"]]].sum(0) for u in un])); kl.append(z["kl"]); s += [p if p != "tools" else x.split("-")[0].replace("t2", "own") for x in (z["source"].tolist() if p == "tools" else [""] * len(z["kl"]))]
    return np.concatenate(V, 1), np.concatenate(kl), np.array(s)
V, kl, src = load(r); V0, kl0, s0 = load(0); assert (src == s0).all(); T = {"text": .6, "hermes": .1, "glaive": .1, "own": .1, "agentic": .1}; ix = {t: np.nonzero(src == t)[0] for t in T}; assert all(len(i) for i in ix.values()), {t: len(i) for t, i in ix.items()}
rng = np.random.default_rng(481); ratio = {t: kl[i].sum() / kl0[i].sum() for t, i in ix.items()}; score = sum(T[t] * ratio[t] for t in T)
two = ""
if r and any(ratio[t] > 1.10 for t in ("hermes", "glaive")):    # one encode's luck is as large: the stop needs the mean of two encodes (lead, 12-23)
    if not all(os.path.exists(f"{D}/b{q}-tools.npz") for q in (0, r)): print("above +10 %: second encode needed"); sys.exit(4)
    kb, k0 = (np.load(f"{D}/b{q}-tools.npz", allow_pickle=True)["kl"] for q in (r, 0)); tl = src[(src != "text") & (src != "agentic")]; assert len(kb) == len(k0) == len(tl); second = {t: kb[tl == t].sum() / k0[tl == t].sum() for t in ("hermes", "glaive")}
    two = "\nAbove +10 % in the first encode, so this mix and uniform were read in a second encode: " + "; ".join(f"{t} {100 * (ratio[t] - 1):+.1f} / {100 * (second[t] - 1):+.1f}, mean {100 * (math.sqrt(ratio[t] * second[t]) - 1):+.1f} %" for t in second) + "."
def ci(i): b = i[rng.integers(0, len(i), (4000, len(i)))]; return np.percentile(100 * (kl[b].sum(1) / kl0[b].sum(1) - 1), [2.5, 97.5])
P(f"\n## Mix L{r}\n\n| | text | hermes | glaive | own | agentic | score 60 / 10 / 10 / 10 / 10 |\n|---|---|---|---|---|---|---|\n| real KL against uniform, % (the loop's own documents) | " + " | ".join(f"{100 * (ratio[t] - 1):+.1f} [{ci(ix[t])[0]:+.1f}, {ci(ix[t])[1]:+.1f}]" for t in T) + f" | {100 * (score - 1):+.1f} |\n| half the dial's sum / KL | " + " | ".join(f"{V[:, ix[t]].sum() / 2 / kl[ix[t]].sum():.2f}" for t in T) + " | |")
P(two) if two else None; MX.setdefault("score", {})[f"L{r}"] = score; MX.setdefault("ratio", {})[f"L{r}"] = ratio
if r: P(f"\nPromised for this step: score {100 * (MX['promise'][f'L{r}'] - 1):+.1f} %; measured {100 * (score / MX['score'][f'L{r - 1}'] - 1):+.1f} %.")
def end(why, last): json.dump({"final": last, "why": why}, open(f"{D}/end.json", "w")); json.dump(MX, open(f"{D}/mixes.json", "w"), indent=0); P(f"\n**The loop ends: {why}. Result: {last}.**"); out.close(); sys.exit(5)
if r:
    bad = [t for t in ("hermes", "glaive") if ratio[t] > 1.10 and math.sqrt(ratio[t] * second[t]) > 1.10]
    if bad: end(f"{' and '.join(bad)} more than 10 % above uniform, mean of two encodes", f"L{r - 1}")
    if score >= MX["score"][f"L{r - 1}"]: end("the score did not fall", f"L{r - 1}")
if r == 3: end("three rounds done", "L3")
rho = lambda a, b: curve[b] / curve[a]; norm = np.array([curve[x] for x in k])
def price(I):                                              # damage of every unit now, in units of the score; half its own, half its family x depth group, both per weight and brought to K 2.5 for the averaging
    d = sum(T[t] * V[:, i].sum(1) / V[:, i].sum() * kl[i].sum() / kl0[i].sum() for t, i in I.items()) / norm; x = d / w; tm = max(d.sum() / w.sum(), 1e-30); o = np.zeros(len(un))
    for g in set(grp): m = grp == g; o[m] = .5 * np.maximum(x[m], 0) + .5 * max(d[m].sum() / w[m].sum(), .1 * tm)
    return o * w * norm
d = price(ix); Bs = np.stack([price({t: i[rng.integers(0, len(i), len(i))] for t, i in ix.items()}) for _ in range(500)]); up = np.array([x + .5 if x < 4 else np.nan for x in k]); dn = np.array([x - .5 if x > 2 else np.nan for x in k])
ru, rd = (np.array([rho(a, b) if b == b else np.nan for a, b in zip(k, q)]) for q in (up, dn)); gain, loss = (1 - ru) / w, (rd - 1) / w                      # fall / rise of the damage per weight for half a bit
def balance(x, s=1.0): f = lambda l: w[np.nan_to_num(x * gain, nan=-1) > l].sum() - w[np.nan_to_num(x * loss, nan=np.inf) < l].sum(); g = np.geomspace(1e-14, 1e-4, 4000); return g[int(np.argmin([abs(f(l)) for l in g]))]
lam = balance(d); okU = np.nanpercentile(Bs * gain, 5, axis=0) > lam; okD = np.nanpercentile(Bs * loss, 95, axis=0) < lam; okU &= k < 4; okD &= k > 2; dam = np.log2(d / w); sp = lambda q: math.sqrt(np.average((q - np.average(q, weights=w)) ** 2, weights=w))
P(f"\nMarginals (damage per weight, log2): spread {sp(dam):.2f}; by depth quarter " + " / ".join(f"{np.average(dam[L // 6 == q], weights=w[L // 6 == q]) - np.average(dam, weights=w):+.2f}" for q in range(4)) + f". Units that may go up {okU.sum()}, down {okD.sum()} (clear of the document noise).")
g0 = math.gcd(*[int(x) // 16 for x in w]); S = (w / 16 / g0).round().astype(int)
def solve(mu):
    lim = int(S.sum() * cap) + 1; N = 2 * lim + 1; best = np.full(N, np.inf); best[lim] = 0; bp = []
    for i in range(len(un)):
        new = best.copy(); b = np.zeros(N, np.int8)
        for s, ok, dl in ((1, okU[i], d[i] * (ru[i] - 1) if okU[i] else 0), (-1, okD[i], d[i] * (rd[i] - 1) if okD[i] else 0)):
            if not ok: continue
            sh = np.full(N, np.inf); c = s * S[i]
            if c > 0: sh[c:] = best[:N - c]
            else: sh[:c] = best[-c:]
            sh = sh + dl + mu * w[i]; m = sh < new; new[m] = sh[m]; b[m] = s
        best = new; bp.append(b)
    n, mv = lim, np.zeros(len(un), int)
    for i in range(len(un) - 1, -1, -1): mv[i] = bp[i][n]; n -= mv[i] * S[i]
    assert n == lim; return mv
lo, hi = 0.0, float(np.nanmax(np.abs(d * gain))); mv = solve(0.0)
if w[mv != 0].sum() > cap * w.sum():
    for _ in range(18):
        mu = (lo + hi) / 2; q = solve(mu)
        if w[q != 0].sum() > cap * w.sum(): lo = mu
        else: hi, mv = mu, q
if not mv.any(): end("no move is clear of the document noise", f"L{r}")
nk = k + .5 * mv; assert (nk * w).sum() == (k * w).sum() and nk.min() >= 2 and nk.max() <= 4; dl = float((d * np.array([rho(a, b) - 1 for a, b in zip(k, nk)])).sum()); MX["maps"][f"L{r + 1}"] = {u["name"]: float(x) for u, x in zip(un, nk)}; MX.setdefault("promise", {})[f"L{r + 1}"] = 1 + dl / score; json.dump(MX, open(f"{D}/mixes.json", "w"), indent=0)
P(f"\nMoves to L{r + 1}: {100 * w[mv > 0].sum() / w.sum():.0f} % of the weights up, {100 * w[mv < 0].sum() / w.sum():.0f} % down, half a bit each. Mean K by depth quarter " + " / ".join(f"{np.average(nk[L // 6 == q], weights=w[L // 6 == q]):.2f}" for q in range(4)) + "; by family " + ", ".join(f"{f} {np.average(nk[m], weights=w[m]):.2f}" for f in sorted({u['role'] for u in un}) for m in [np.array([u['role'] == f for u in un])]) + "."); out.close()
