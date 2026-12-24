#!/usr/bin/env python3
"""map481.py DIAL.npz PRICE.json OUTDIR (no card, no KL read): dial2b.py's sums -> marks of PREREG.md (text dial), the three dials by depth and role, the maps DM-2.5 (mix) and DT-2.5 (text).  Exit 0 = all four marks pass, 4 = not.
OUTDIR/maps.json {"maps": {..}, "pass": bool, "price": {..}}, OUTDIR/marks.md"""
import json, math, sys
import numpy as np
z = np.load(sys.argv[1]); J = json.load(open(sys.argv[2])); out = open(f"{sys.argv[3]}/marks.md", "w"); P = lambda s="": print(s, file=out); un, curve, bands = J["units"], {float(k): v for k, v in J["curve"].items()}, J["bands"]
ix = {k: i for i, k in enumerate(z["keys"].tolist())}; w = np.array([u["numel"] for u in un], float); L = np.array([u["layer"] for u in un]); part = z["part"]; V = np.stack([z["K"][[ix[k] for k in u["keys"]]].sum(0) for u in un]); assert sorted(k for u in un for k in u["keys"]) == sorted(ix)
F2 = np.stack([.5 * (z["F"][[ix[k] for k in u["keys"]]].sum(0)) ** 2 for u in un]); band = np.array([u["band"] for u in un]); grp = np.array([f"{u['role']}-{u['layer'] // 6}" for u in un]); wt = lambda x: x / w
def rk(v): v = np.asarray(v); _, inv, c = np.unique(v, return_inverse=True, return_counts=True); return (np.cumsum(c) - (c - 1) / 2)[inv]
rho = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]); by = lambda x: np.array([x[band == b].sum() / w[band == b].sum() for b in bands]); quarters = lambda x: [100 * x[L // 6 == q].sum() / x.sum() for q in range(4)]
ref = {l: np.array([J["damage"][l][u["name"]] for u in un]) for l in J["damage"]}; D, G = {}, {}
P("| dial | documents | scored rows | KL a row | half the sum / KL [95 %, documents] | layers 0-5 | 6-11 | 12-17 | 18-23 [95 %] | rank corr. with `price`, 24 bands | 126 units | odd / even documents, 24 bands |\n|---|---|---|---|---|---|---|---|---|---|---|---|"); rng = np.random.default_rng(481)
for p in ("text", "tools", "agentic"):
    d = np.nonzero(part == p)[0]; v = V[:, d]; kl = z["kl"][d]; B = rng.integers(0, len(d), (2000, len(d))); s = v[:, B].sum(2); r = s.sum(0) / 2 / kl[B].sum(1); q4 = 100 * s[L // 6 == 3].sum(0) / s.sum(0); x = v.sum(1); D[p] = x / x.sum(); h = [v[:, i::2].sum(1) for i in (0, 1)]
    G[p] = {"sum": x.sum() / 2 / kl.sum(), "q": quarters(x), "band": rho(by(x), by(ref["M"])), "unit": rho(wt(x), wt(ref["M"])), "half": rho(by(h[0]), by(h[1])), "MC": rho(by(x), by(ref["MC"]))}; g = G[p]
    P(f"| {p} | {len(d)} | {int(z['rows'][d].sum())} | {kl.sum() / z['rows'][d].sum():.4f} | {g['sum']:.2f} [{np.percentile(r, 2.5):.2f}, {np.percentile(r, 97.5):.2f}] | " + " | ".join(f"{q:.1f}" for q in g["q"][:3]) + f" | {g['q'][3]:.1f} [{np.percentile(q4, 2.5):.1f}, {np.percentile(q4, 97.5):.1f}] | {g['band']:.2f} | {g['unit']:.2f} | {g['half']:.2f} |")
g = G["text"]; q0 = quarters(ref["M"]); P(f"| `price`'s 90 reads (M) | | | | | " + " | ".join(f"{q:.1f}" for q in q0) + " | - | - | |"); P(f"| `price`'s 30 other reads (MC) | | | | | " + " | ".join(f"{q:.1f}" for q in quarters(ref["MC"])) + f" | {rho(by(ref['MC']), by(ref['M'])):.2f} | {rho(wt(ref['MC']), wt(ref['M'])):.2f} | |")
P(f"\nText dial against MC's reads, 24 bands: {g['MC']:.2f}.  Units with a negative sum: " + ", ".join(f"{p} {int((D[p] < 0).sum())}" for p in D) + f".  Text against tools: {rho(by(D['text']), by(D['tools'])):.2f} over bands; text against agentic {rho(by(D['text']), by(D['agentic'])):.2f}.")
s2 = F2[:, part == "text"].sum(1); P(f"Second-order price (sampled labels, each unit alone, text; descriptive): sum / KL {s2.sum() / z['kl'][part == 'text'].sum():.2f}, quarters " + " / ".join(f"{q:.1f}" for q in quarters(s2)) + f", rank correlation with `price` {rho(by(s2), by(ref['M'])):.2f} over bands, {rho(wt(s2), wt(ref['M'])):.2f} over units.")
M = {"1 sum rule": abs(g["sum"] - 1) <= .25, "2 depth": g["q"][3] >= 18 and max(abs(a - b) for a, b in zip(g["q"], (42.3, 16.5, 18.9, 22.3))) <= 8, "3 rank correlation": g["band"] >= .6 and g["unit"] >= .5, "4 split halves": g["half"] >= .8}; ok = all(M.values())
P("\n**Marks (text dial):** " + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in M.items()) + f" -> **{'PASS' if ok else 'NOT PASSED'}**"); KS = [1.5, 2, 2.5, 3, 3.5, 4]; grain = math.gcd(*[int(x) // 16 for x in w]); S = [int(x) // 16 // grain for x in w]


def price(share):
    x = wt(share); tm = share.sum() / w.sum(); o = np.zeros(len(un))
    for b in set(grp): i = grp == b; o[i] = .5 * np.maximum(x[i], 0) + .5 * max(share[i].sum() / w[i].sum(), .1 * tm)
    return o * w


def solve(p, K0=2.5):
    N = round((K0 - KS[0]) * 2) * sum(S); best = np.full(N + 1, np.inf); best[0] = 0; bp = np.zeros((len(un), N + 1), np.int8)
    for i in range(len(un)):
        new = np.full(N + 1, np.inf)
        for j, K in enumerate(KS):
            o = j * S[i]
            if o > N: break
            c = best[:N + 1 - o] + p[i] * curve[K]; m = c < new[o:]; new[o:][m] = c[m]; bp[i, o:][m] = j
        best = new
    n, m = N, {}
    for i in range(len(un) - 1, -1, -1): j = int(bp[i, n]); m[un[i]["name"]] = KS[j]; n -= j * S[i]
    assert n == 0; assert sum(u["numel"] * m[u["name"]] for u in un) == K0 * w.sum(); return m


mix = .6 * D["text"] + .3 * D["tools"] + .1 * D["agentic"]; pr = {"DM-2.5": price(mix), "DT-2.5": price(D["text"])}; maps = {a: solve(p) for a, p in pr.items()}; mk = lambda m, i: (w[i] * np.array([m[u["name"]] for u in un])[i]).sum() / w[i].sum(); role = np.array([u["role"] for u in un])
P("\n| mean K | " + " | ".join(f"layers {6 * q}-{6 * q + 5}" for q in range(4)) + " | " + " | ".join(sorted(set(role))) + " | units at 1.5 / 4 | weights off 2.5 | promised KL against uniform |\n|---|" + "---|" * (7 + len(set(role))))
for a, m in maps.items(): p = pr[a] / pr[a].sum(); P(f"| {a} | " + " | ".join(f"{mk(m, L // 6 == q):.2f}" for q in range(4)) + " | " + " | ".join(f"{mk(m, role == r):.2f}" for r in sorted(set(role))) + f" | {sum(v == 1.5 for v in m.values())} / {sum(v == 4 for v in m.values())} | {100 * w[[m[u['name']] != 2.5 for u in un]].sum() / w.sum():.0f} % | {100 * (sum(x * curve[m[u['name']]] for x, u in zip(p, un)) - 1):+.1f} % |")
json.dump({"maps": maps, "pass": bool(ok), "marks": {k: bool(v) for k, v in M.items()}, "price": {a: {u["name"]: float(x) for u, x in zip(un, p)} for a, p in pr.items()}, "shares": {p: {u["name"]: float(x) for u, x in zip(un, v)} for p, v in D.items()}}, open(f"{sys.argv[3]}/maps.json", "w"), indent=0); out.close(); print(open(f"{sys.argv[3]}/marks.md").read()); sys.exit(0 if ok else 4)
