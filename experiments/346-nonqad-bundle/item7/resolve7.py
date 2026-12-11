#!/usr/bin/env python3
"""resolve7.py (w346 item 7, CPU) -- see PREREG7.md. Re-solves w327's f2s knapsack with kfit3's depth compounding and #118's family factors.
Usage: resolve7.py IN_DIR OUT_JSON   (IN_DIR = data/w346/item7/in)"""
import gzip, json, math, statistics as st, sys
from collections import defaultdict
import numpy as np
D, OUT = sys.argv[1], sys.argv[2]
KS = (2.0, 2.5, 3.0)
P = defaultdict(dict)
for K in KS:
    for l in open(f"{D}/w309-K{K:g}-log.jsonl"):
        r = json.loads(l); P[r["key"]][K] = r["proxy_err_2s"]
M = json.load(open(f"{D}/map214-2.50.json"))["weights"]
units = sorted(M, key=lambda w: (int(w.split(".")[1]), w))
layer = {u: int(u.split(".")[1]) for u in units}; fam = {u: u.split(".")[2] for u in units}
numel = {u: M[u]["rows"] * M[u]["cols"] for u in units}; ship = {u: M[u]["rate"] for u in units}; keys = {u: M[u]["keys"] for u in units}
FULL = {l for l in range(64) if l % 4 == 3}; FLOOR_L = FULL | {0, 63}
Bstar = sum(numel[u] * ship[u] for u in units)
MENU = [1.25 + 0.125 * i for i in range(int((4.5 - 1.25) / 0.125) + 1)]
def kfam(k): return ".".join(k.split(".")[-2:])
lg = {k: {K: math.log2(v[K]) for K in KS} for k, v in P.items()}
slo = defaultdict(list); shi = defaultdict(list)
for k, v in lg.items(): slo[kfam(k)].append((v[2.5] - v[2.0]) / 0.5); shi[kfam(k)].append((v[3.0] - v[2.5]) / 0.5)
SLO = {f: st.median(x) for f, x in slo.items()}; SHI = {f: st.median(x) for f, x in shi.items()}
def lf(k, K):                                                     # knap327.py's price curve, verbatim
    v = lg[k]
    if K < 2.0: return v[2.0] + SLO[kfam(k)] * (K - 2.0)
    if K > 3.0: return v[3.0] + SHI[kfam(k)] * (K - 3.0)
    lo, hi = (2.0, 2.5) if K <= 2.5 else (2.5, 3.0)
    return v[lo] + (v[hi] - v[lo]) * (K - lo) / 0.5
def f2s(u, K): return sum(2 ** lf(x, K) for x in keys[u])
# ---- kfit3 model
fit = json.load(open(f"{D}/fit129c.out.json")); mdl = fit["model"]
q, c0, kap = mdl["q"], mdl["c0"], np.array(mdl["kappa"]); NL1 = len(kap)        # 65: layers 0..63 + head
TS = {t["w"]: t for t in mdl["tensors"]}
menu = json.load(gzip.open(f"{D}/menu129.json.gz")); MT = {t["w"]: t for t in menu["tensors"]}
def menu_err(u, K):
    o = {x["K"]: x["err"] for x in MT[u]["opts"]}; return o.get(K)
R = {}; Rspread = []
for u in units:
    g = [menu_err(u, K) / f2s(u, K) for K in KS if menu_err(u, K)]
    R[u] = math.exp(st.mean(math.log(x) for x in g)); Rspread.append(max(g) / min(g))
def model_cost(u, K):
    t = TS[u]; e = f2s(u, K) * R[u]
    return t["s"] * t["eb"] * (e / t["eb"]) ** q
def kl_from_X(X):
    Pv = c0
    for l in range(NL1): Pv = Pv * (1 + kap[l] * X[l]) + X[l]
    return Pv
def grad_X(X):
    Pl = [c0]
    for l in range(NL1): Pl.append(Pl[-1] * (1 + kap[l] * X[l]) + X[l])
    g = np.zeros(NL1); acc = 1.0
    for l in range(NL1 - 1, -1, -1): g[l] = acc * (Pl[l] * kap[l] + 1); acc *= (1 + kap[l] * X[l])
    return g
def layerX(Ks):
    X = np.zeros(NL1)
    for u in units: X[layer[u]] += model_cost(u, Ks[u])
    return X
def predict(Ks): return kl_from_X(layerX(Ks))
FAM118 = {"attn_k": 0.73, "attn_v": 0.81, "attn_qg": 0.92}
def solve(price, floor=True, tr=None):
    lo = {u: (max(MENU[0], ship[u] - 0.25) if floor and layer[u] in FLOOR_L else MENU[0]) for u in units}
    if tr is not None: lo = {u: max(lo[u], ship[u] - tr) for u in units}
    K = dict(lo); used = sum(numel[u] * K[u] for u in units)
    import heapq; h = []
    def push(u):
        if K[u] + 0.125 <= MENU[-1] + 1e-9 and (tr is None or K[u] + 0.125 <= ship[u] + tr + 1e-9):
            gain = price(u, K[u]) - price(u, K[u] + 0.125); heapq.heappush(h, (-gain / (numel[u] * 0.125), u))
    for u in units: push(u)
    while h:
        g, u = heapq.heappop(h)
        if used + numel[u] * 0.125 > Bstar: continue
        K[u] += 0.125; used += numel[u] * 0.125; push(u)
    return K
def iterate(cost_fn, tag, tr=None):
    Ks = dict(ship); hist = []
    for it in range(8):
        G = grad_X(layerX(Ks)) if True else None
        price = lambda u, k: G[layer[u]] * cost_fn(u, k)
        new = solve(price, tr=tr)
        d = 0.5 * sum(numel[u] * abs(new[u] - Ks[u]) for u in units) / Bstar
        hist.append(round(d, 5)); Ks = new
        if d < 1e-4: break
    return Ks, hist, G
def dist(a, b): return 0.5 * sum(numel[u] * abs(a[u] - b[u]) for u in units) / Bstar
def tsv(p):
    K = {}
    for l in open(p):
        k, v = l.split()[:2]; K[k] = float(v)
    out = {}
    for u in units: out[u] = K[keys[u][0]]
    return out
fnon = tsv(f"{D}/F-nonorm_full_K.tsv"); fnor = tsv(f"{D}/F-norm_full_K.tsv")
unif = {u: 2.5 for u in units}
Gship = grad_X(layerX(ship))
cB = lambda u, k: FAM118.get(fam[u], 1.0) * f2s(u, k)
KB, hB, GB = iterate(cB, "B-lit")
KA, hA, GA = iterate(model_cost, "A-mod")
KA5, hA5, _ = iterate(model_cost, "A-mod-tr0.5", tr=0.5)
KA25, hA25, _ = iterate(model_cost, "A-mod-tr0.25", tr=0.25)
KA125, hA125, _ = iterate(model_cost, "A-mod-tr0.125", tr=0.125)
# plain f2s with no G (= w327's F-nonorm, re-derived here as a solver check) and G only
Kplain = solve(lambda u, k: f2s(u, k))
def summ(Ks):
    byf = defaultdict(lambda: [0, 0, 0]); byd = defaultdict(lambda: [0, 0, 0])
    for u in units:
        for d, kk in ((byf, fam[u]), (byd, f"L{16*(layer[u]//16):02d}-{16*(layer[u]//16)+15:02d}")):
            d[kk][0] += numel[u]; d[kk][1] += numel[u] * ship[u]; d[kk][2] += numel[u] * Ks[u]
    f = lambda d: {k: [round(v[1] / v[0], 3), round(v[2] / v[0], 3)] for k, v in sorted(d.items())}
    return {"family_shipK_armK": f(byf), "depth_shipK_armK": f(byd)}
arms = {"shipped": ship, "F-nonorm (#313)": fnon, "F-norm (#313)": fnor, "plain f2s, floors (re-solve)": Kplain, "B-lit": KB, "A-mod": KA, "A-mod trust 0.5 (post hoc)": KA5, "A-mod trust 0.25 (post hoc)": KA25, "A-mod trust 0.125 (post hoc)": KA125}
base = predict(ship)
res = {"Bstar_bits": Bstar, "model": {"q": q, "c0": c0, "kappa_every8": [round(float(x), 3) for x in kap[::8]], "kappa_nonzero_from_layer": int(np.argmax(kap > 1e-9)),
       "X_total_shipped": float(layerX(ship).sum()), "kl_model_shipped": base,
       "R_spread_max_over_min_per_unit": {"median": st.median(Rspread), "p90": sorted(Rspread)[int(0.9 * len(Rspread))], "max": max(Rspread)}},
       "G_shipped_every4": {str(l): round(float(Gship[l]), 4) for l in range(0, 64, 4)}, "G_B_every4": {str(l): round(float(GB[l]), 4) for l in range(0, 64, 4)},
       "G_A_every4": {str(l): round(float(GA[l]), 4) for l in range(0, 64, 4)},
       "iter_moves": {"B-lit": hB, "A-mod": hA}, "arms": {}}
for n, Ks in arms.items():
    res["arms"][n] = {"model_kl_ratio_vs_shipped": predict(Ks) / base, "bits": sum(numel[u] * Ks[u] for u in units), "D_to_shipped": dist(Ks, ship),
                      "D_to_F-nonorm": dist(Ks, fnon), "D_to_F-norm": dist(Ks, fnor), **summ(Ks)}
Dn = res["arms"]["F-nonorm (#313)"]["D_to_shipped"]
for n in ("B-lit", "A-mod"):
    a = res["arms"][n]
    res[n + "_rule"] = {"i_model_reproduces_313 (pred F-nonorm >= 1.10)": bool(res["arms"]["F-nonorm (#313)"]["model_kl_ratio_vs_shipped"] >= 1.10),
                        "ii_near_shipped (D <= 0.5 D(F-nonorm))": bool(a["D_to_shipped"] <= 0.5 * Dn),
                        "iii_pred_gain (<= 0.99)": bool(a["model_kl_ratio_vs_shipped"] <= 0.99),
                        "between": bool(a["D_to_F-nonorm"] + a["D_to_shipped"] <= 1.1 * Dn)}
json.dump(res, open(OUT, "w"), indent=1)
for n, a in res["arms"].items(): print(f"{n:32s} pred KL x{a['model_kl_ratio_vs_shipped']:.3f}  D(shipped) {a['D_to_shipped']:.3f}  D(F-nonorm) {a['D_to_F-nonorm']:.3f}  bits/B* {a['bits']/Bstar:.5f}")
print(json.dumps({k: res[k] for k in ("B-lit_rule", "A-mod_rule", "iter_moves")}, indent=1)); print(json.dumps(res["model"], indent=1))
