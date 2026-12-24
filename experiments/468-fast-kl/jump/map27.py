#!/usr/bin/env python3
"""map27.py A27DIR W480 OUT.json (CPU, no card) -- the ONE jump map on the 27B at DW's mean K (2.5), quarter steps 2-4 (rules: PREREG-JUMP.md).  Fit data only: step A's two pricing passes and w480's 58 mix reads on the same probe texts.
  start      a unit's damage = mean of the two passes' shares (each brought to K 2.5 by the measured rate curve; half a matrix's own, half its family x depth quarter's, as in the loop)
  correct    band factors (24, shrunk to 1 with sd 0.15), one exponent g and one FIXED COST of any change, fitted on the typical-document responses of the 58 mixes
  choose     least log damage + fixed cost x share of the weights whose rate leaves DW's, exact bytes (knapsack)"""
import hashlib, json, os, sys
import numpy as np
from scipy.optimize import least_squares
A, W, om = sys.argv[1:4]; sys.path[:0] = [os.environ.get("TYPICAL", "/workspace/radiance-ktq-research/tools/eval"), f"{W}/code27"]
import dwmap as DM  # noqa: E402
from typical import hl  # noqa: E402
J = lambda p: json.load(open(p)); st = J(f"{W}/run27/st25/state.json")["units"]; N = [u["name"] for u in st]; w = np.array([u["numel"] for u in st], float); L = np.array([u["layer"] for u in st]); grp = np.array([f"{u['role']}-{u['layer'] // 16}" for u in st]); C = J(f"{W}/code27/curve27.json")["curve"]; r = np.vectorize(lambda k: C[f"{k:g}"]); bands = sorted({u["band"] for u in st}); b = np.array([bands.index(u["band"]) for u in st]); nb = len(bands); MENU = [2 + i / 4 for i in range(9)]; SHRINK = .15
def load(t): z = np.load(f"{A}/{t}.npz", allow_pickle=True); ix = {k: i for i, k in enumerate(z["keys"].tolist())}; return np.stack([z["K"][[ix[k] for k in u["keys"]]].sum(0) for u in st]) / 2
VU, VD = load("U"), load("DW"); mU = np.full(len(N), 2.5); dw = J(f"{W}/data27/mapDW.json"); mD = np.array([dw[n] for n in N]); RD = []
for ds, pat, m0 in ((f"{W}/run27/st25/round0/design.json", f"{W}/run27/st25/round0/reads/{{}}.json", mU), (f"{W}/data27/design-dw2.json", f"{W}/run27lad/probe/25b-{{}}.json", mD)):
    D = J(ds)["mixes"]; q = lambda m: np.array([d["kl_sum"] for d in J(pat.format(m))["docs"]]); assert len(D) == 29; RD.append((m0, np.array([D[m]["K"] for m in D], float), np.array([q(m) for m in D]), q("C")))
rk, rc = r(np.concatenate([x[1] for x in RD])), r(np.concatenate([np.tile(x[0], (29, 1)) for x in RD]))
def smooth(s):
    x = s / w; tm = s.sum() / w.sum(); o = np.zeros(len(w))
    for g in set(grp): m = grp == g; o[m] = .5 * np.maximum(x[m], 0) + .5 * max(s[m].sum() / w[m].sum(), .1 * tm)
    return o * w / (o * w).sum()
def model(iu, id_):
    """documents -> damage shares, g, fixed cost"""
    P = (smooth(VU[:, iu].sum(1)) + smooth(VD[:, id_].sum(1) / r(mD))) / 2; y = np.concatenate([[hl(np.log(R[k][i] / c[i])) for k in range(29)] for (_, _, R, c), i in zip(RD, (iu, id_))])
    def f(v): d = P * np.exp(v[:nb][b]); return np.r_[(np.exp(v[nb]) * np.log((rk @ d) / (rc @ d)) + v[nb + 1] - y) / .012, v[:nb] / SHRINK, v[nb] / .3, v[nb + 1] / .05]
    v = least_squares(f, np.zeros(nb + 2)).x; d = P * np.exp(v[:nb][b]); return d / d.sum(), float(np.exp(v[nb])), float(v[nb + 1])
def solve(d, co):
    k = mD
    for _ in range(3): k = np.array(DM.solve([int(x) for x in w], [[d[i] * C[f"{x:g}"] / (r(k) @ d) + (co * w[i] / w.sum() if x != mD[i] else 0) for x in MENU] for i in range(len(w))], 2.5, MENU), float)
    return k
def gain(m, k): d, g, co = m; a = g * np.log((r(k) @ d) / (r(mD) @ d)); s = float(w[k != mD].sum() / w.sum()); return [100 * float(np.expm1(a)), 100 * float(np.expm1(a + co * s)), 100 * s]
full = model(np.arange(65), np.arange(52)); k = solve(full[0], full[2]); assert (k * w).sum() == (mD * w).sum() and set(k) <= set(MENU); mp = dict(zip(N, map(float, k))); rng = np.random.default_rng(498); cf = []
for _ in range(8):
    a, c = rng.permutation(65), rng.permutation(52); m = [model(a[:32], c[:26]), model(a[32:], c[26:])]; cf += [gain(m[1 - i], solve(m[i][0], m[i][2])) for i in (0, 1)]
cf = np.array(cf); sha = hashlib.sha256(json.dumps(sorted(mp.items())).encode()).hexdigest(); fam = np.array([u["role"] for u in st])
json.dump({"map": mp, "rates_sha256": sha, "DW_rates_sha256": hashlib.sha256(json.dumps(sorted((n, float(x)) for n, x in dw.items())).encode()).hexdigest(), "g": full[1], "fixed_cost": full[2], "predicted_%": {"without the fixed cost": gain(full, k)[0], "with it": gain(full, k)[1], "share of weights off DW": gain(full, k)[2], "cross-fitted without / with": cf[:, :2].mean(0).tolist(), "sd over 16 half splits": cf[:, :2].std(0).tolist()}}, open(om, "w"), indent=0)
print("map", sha); print("predicted against DW, %%: in sample %.2f without the fixed cost, %.2f with it; chosen on half the documents and priced on the other half %.2f / %.2f [sd %.2f / %.2f]; weights off DW %.0f %%; g %.2f, fixed cost %.1f %%" % (*gain(full, k)[:2], *cf[:, :2].mean(0), *cf[:, :2].std(0), gain(full, k)[2], full[1], 100 * full[2]))
print("| kind | moves against DW, bits a weight, layers 0-15 / 16-31 / 32-47 / 48-63 |\n|---|---|"); [print(f"| {f} | " + " / ".join(f"{((k - mD) * w)[(fam == f) & (L // 16 == q)].sum() / w[(fam == f) & (L // 16 == q)].sum():+.2f}" for q in range(4)) + " |") for f in sorted(set(fam))]
