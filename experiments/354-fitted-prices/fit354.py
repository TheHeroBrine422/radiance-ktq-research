#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fit354.py (w354, INDEX #342) -- price tables from the price354 passes, the price model fitted on the V3 search history, and the knapsack picks.

  fit354.py prices --size S --npz price354.npz --maps MAPDIR --out prices-S.json [--boot 1000]
      per unit x candidate: K, first-order P1 = sum d / rows and second-order P2 = 1/2 sum d^2 / rows (KL per scored row of the pass), 90 % document-bootstrap CIs;
      e-curve per unit (second-order only): log e(K) = a + g (K - K_s), anchored at e_s = P2(bf16) (= the shipped code's own quantization-error Fisher price) and
      the moves' e(K_c) ~ P2(c) - e_s (independent errors), slope prior g ~ N(-2 ln 2, 0.35^2) per bit; first-order move curve M1(K): piecewise-linear through
      (K_s, 0) and (K_c, P1(c)).
  fit354.py fit --prices prices-2.50.json,prices-3.00.json,prices-4.00.json --hist hist354.npz --f2s F2SDIR --maps MAPDIR --out fit354.json
      pairs of search-history evals on the same slice / size band / donors (anchor = the band's first full eval on the slice; partner = every other eval with >= 20
      common documents): y = log(sum KL_B / sum KL_A) on their common documents; features x_j = sum_u [phi_j,u(K_B,u) - phi_j,u(K_A,u)] / mean KL_A per row,
      phi from the pass of the band (<= 2.75: 2.50, 3.0-3.25: 3.00, >= 3.5: 4.00; bands outside 2.0-4.5 dropped). Ridge regressions (nested models), CV by search
      round (s173 / s186 / s190 / s195s / s195c left out in turn) and by document halves (fit on half-A y, score on half-B y of the same pairs).
  fit354.py knap --fit fit354.json --prices prices-S.json --maps MAPDIR --size S --model NAME --out DIR
      the knapsack at the shipped trunk bits (sum numel K), menu K_s - 1 .. K_s + 1 in 1/8 steps inside [1, 7] (the priced range), greedy marginal steps on the
      model's per-unit price curves (convexified): DIR/<S>-<NAME>_full_K.tsv (quantmix327 KTSV) + DIR/<S>-<NAME>.json."""
import argparse, json, math, os, re, sys
from collections import defaultdict
import numpy as np

LN2 = math.log(2.0)
G0, GSD = -2 * LN2, 0.35


def unit_numel(m): return {u: v["rows"] * v["cols"] for u, v in m.items()}


def cand_K(name, u, size, maps):
    """the K of candidate `name` at unit u for the pass of `size` (None = bf16)"""
    ks = maps[size][u]["rate"]
    if name == "bf16": return None
    if name in ("m", "p"): return min(7.0, max(1.0, ks + (-0.5 if name == "m" else 0.5)))
    if name.startswith("s"): return maps[name[1:]][u]["rate"]
    if name.startswith("u"): return float(name[1:])
    raise ValueError(name)


def load_maps(d):
    return {s: json.load(open(f"{d}/map-{s}.json"))["weights"] for s in ("2.00", "2.50", "3.00", "3.50", "4.00")}


# ------------------------------------------------------------------------------------------------ prices
def prices(a):
    maps = load_maps(a.maps); z = np.load(a.npz)
    units = list(z["units"]); cands = list(z["cands"]); s1, s2, hit = z["seg_s1"], z["seg_s2"], z["seg_hit"]; rows = z["seg_rows"].astype(float)
    docs = np.array([":".join(d.split(":")[:2]) for d in z["seg_doc"]])
    ud, di = np.unique(docs, return_inverse=True)
    nd = len(ud); nu, nc = len(units), len(cands)
    # per document sums (rows counted for a candidate only on segments where it was evaluated: any unit hit)
    act = hit.any(1)                                                 # [seg, cand]
    # spike guard (common-1210's loss-spike rule, price form): a segment whose second-order sum per row for a candidate exceeds SPIKE x that candidate's median
    # over its priced segments is dropped for that candidate (the 2.50 pass: one 803-row segment at 2,834 x the median for K+1/2, 94 % of its total)
    wr0 = z["seg_wrows"] if "seg_wrows" in z.files else rows[:, None] * act
    dropped = {}
    s1 = s1.copy(); s2 = s2.copy(); hit = hit.copy(); wr0 = wr0.copy()
    for ci, c in enumerate(cands):
        ev = np.nonzero(act[:, ci])[0]
        if len(ev) == 0: continue
        r2 = s2[ev, :, ci].sum(1) / np.maximum(wr0[ev, ci], 1); med = np.median(r2)
        bad = ev[r2 > a.spike * med]
        for b in bad: s1[b, :, ci] = 0; s2[b, :, ci] = 0; hit[b, :, ci] = False; wr0[b, ci] = 0
        dropped[c] = [(int(b), float(r2[list(ev).index(b)] / med), str(z["seg_doc"][b])) for b in bad]
    act = hit.any(1)
    D1 = np.zeros((nd, nu, nc)); D2 = np.zeros((nd, nu, nc)); DR = np.zeros((nd, nc))
    np.add.at(D1, di, s1); np.add.at(D2, di, s2); np.add.at(DR, di, wr0)    # importance-weighted rows of the segments a candidate was priced on
    R = DR.sum(0); P1 = D1.sum(0) / np.maximum(R, 1); P2 = D2.sum(0) / np.maximum(R, 1)
    rng = np.random.default_rng(354); B = a.boot
    b1 = np.zeros((B, nu, nc), np.float32); b2 = np.zeros((B, nu, nc), np.float32)
    for b in range(B):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
        r = (w[:, None] * DR).sum(0)
        b1[b] = np.tensordot(w, D1, 1) / np.maximum(r, 1); b2[b] = np.tensordot(w, D2, 1) / np.maximum(r, 1)
    q1 = np.quantile(b1, [0.05, 0.95], axis=0); q2 = np.quantile(b2, [0.05, 0.95], axis=0)
    ib = cands.index("bf16") if "bf16" in cands else None
    out = {"size": a.size, "docs": int(nd), "segments": int(len(docs)), "rows_per_cand": dict(zip(cands, R.tolist())), "cands": cands,
           "spike": a.spike, "spike_dropped": dropped, "evals_per_cand": {c: int(act[:, ci].sum()) for ci, c in enumerate(cands)}, "units": {}}
    gs = []
    for ui, u in enumerate(units):
        ks = maps[a.size][u]["rate"]
        e_s = float(P2[ui, ib]) if ib is not None else None
        rec = {"K_s": ks, "e_s": e_s, "e_s_ci": [float(q2[0, ui, ib]), float(q2[1, ui, ib])] if ib is not None else None,
               "a_s": float(-P1[ui, ib]) if ib is not None else None, "c": {}}
        pts = []
        for ci, c in enumerate(cands):
            if R[ci] == 0: continue
            K = cand_K(c, u, a.size, maps)
            rec["c"][c] = {"K": K, "P1": float(P1[ui, ci]), "P1_ci": [float(q1[0, ui, ci]), float(q1[1, ui, ci])], "P2": float(P2[ui, ci]),
                           "P2_ci": [float(q2[0, ui, ci]), float(q2[1, ui, ci])], "hit": bool(hit[:, ui, ci].any())}
            if K is not None and abs(K - ks) > 1e-9 and hit[:, ui, ci].any() and e_s:
                ec = P2[ui, ci] - e_s
                if ec > 0.05 * e_s: pts.append((K - ks, math.log(ec)))
        if e_s and e_s > 0:                                          # MAP fit of (a, g): anchor (weight 25) + points (weight 1) + slope prior
            A = [[1.0, 0.0]]; y = [math.log(e_s)]; w = [25.0]
            for dk, le in pts: A.append([1.0, dk]); y.append(le); w.append(1.0)
            A = np.array(A); y = np.array(y); W = np.diag(w)
            Pm = np.diag([0.0, 1.0 / GSD ** 2]); pm = np.array([0.0, G0 / GSD ** 2])
            th = np.linalg.solve(A.T @ W @ A + Pm, A.T @ W @ y + pm)
            rec["ecurve"] = {"a": float(th[0]), "g": float(th[1]), "npts": len(pts)}
            gs.append(th[1])
        out["units"][u] = rec
    out["ecurve_g_median"] = float(np.median(gs)) if gs else None
    rel = []
    for ci, c in enumerate(cands):
        h = np.abs(q2[1, :, ci] - q2[0, :, ci]) / np.maximum(np.abs(P2[:, ci]), 1e-30) / 2
        rel.append((c, float(np.median(h[P2[:, ci] > 0])) if (P2[:, ci] > 0).any() else None,
                    float(np.median((q1[1, :, ci] - q1[0, :, ci]) / 2 / np.maximum(np.abs(P1[:, ci]), 1e-30)))))
    out["ci_rel_halfwidth_median"] = {c: {"P2": r2, "P1": r1} for c, r2, r1 in rel}
    if ib is not None:
        out["check_P1bf16_vs_2P2bf16"] = {"sum_P1_bf16": float(P1[:, ib].sum()), "sum_P2_bf16": float(P2[:, ib].sum()), "pass_kl_row": None}
    json.dump(out, open(a.out, "w"), indent=0)
    print(json.dumps({k: v for k, v in out.items() if k != "units"}, indent=1))


# ------------------------------------------------------------------------------------------------ features
class Feat:
    """per-unit feature curves phi(K) for one pass (prices-S.json) + f2s"""
    def __init__(self, pr, f2s, maps):
        self.pr = pr; self.f2s = f2s; self.maps = maps; self.size = pr["size"]

    def e2(self, u, K):
        r = self.pr["units"][u]; e = r.get("ecurve")
        if e is None: return 0.0
        return math.exp(e["a"] + e["g"] * (K - r["K_s"]))

    def m1(self, u, K):
        r = self.pr["units"][u]; pts = [(r["K_s"], 0.0)] + [(c["K"], c["P1"]) for n, c in r["c"].items() if c["K"] is not None and c["hit"] and abs(c["K"] - r["K_s"]) > 1e-9]
        pts = sorted(dict(pts).items())
        if len(pts) == 1: return 0.0
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        if K <= xs[0]: j = 0
        elif K >= xs[-1]: j = len(xs) - 2
        else: j = max(i for i in range(len(xs) - 1) if xs[i] <= K)
        return ys[j] + (ys[j + 1] - ys[j]) * (K - xs[j]) / (xs[j + 1] - xs[j])

    def fs(self, u, K):
        return sum(2.0 ** self.f2s(k, K) for k in self.maps["2.50"][u]["keys"])


def f2s_model(d):
    """w327's log2 f2s(key, K): piecewise-linear over K 2 / 2.5 / 3, family-median slopes outside (knap327.lf)"""
    import statistics as st
    KS = (2.0, 2.5, 3.0); P = defaultdict(dict)
    for K in KS:
        for l in open(f"{d}/w309-K{K:g}-log.jsonl"):
            r = json.loads(l); P[r["key"]][K] = r["proxy_err_2s"]
    kfam = lambda k: ".".join(k.split(".")[-2:])
    lg = {k: {K: math.log2(v[K]) for K in KS} for k, v in P.items()}
    slo = defaultdict(list); shi = defaultdict(list)
    for k, v in lg.items(): slo[kfam(k)].append((v[2.5] - v[2.0]) / 0.5); shi[kfam(k)].append((v[3.0] - v[2.5]) / 0.5)
    SLO = {f: st.median(x) for f, x in slo.items()}; SHI = {f: st.median(x) for f, x in shi.items()}

    def lf(k, K):
        v = lg[k]
        if K < 2.0: return v[2.0] + SLO[kfam(k)] * (K - 2.0)
        if K > 3.0: return v[3.0] + SHI[kfam(k)] * (K - 3.0)
        lo, hi = (2.0, 2.5) if K <= 2.5 else (2.5, 3.0)
        return v[lo] + (v[hi] - v[lo]) * (K - lo) / 0.5
    return lf


FAMS = ("attn_k", "attn_output", "attn_qg", "attn_v", "ffn_down", "ffn_gate_up", "ssm_out", "ssm_qkv", "ssm_z")


def fam_of(u): return u.split(".")[2]


def depth_of(u): return int(u.split(".")[1]) / 63.0


DQ = ("dq0", "dq1", "dq2", "dq3")                                   # depth quartiles (layers 0-15, 16-31, 32-47, 48-63)
KB = ("K<2", "K2-3", "K3-4", "K>=4")                                 # the unit's K at the priced point


def kbin(K): return KB[0] if K < 2 else KB[1] if K < 3 else KB[2] if K < 4 else KB[3]


def feature_names():
    """price features; every one but m1 is >= 0 and falls with K, and the fit keeps their weights >= 0 (NNLS), so every fitted price curve falls with K"""
    n = ["e2"] + [f"e2|{f}" for f in FAMS] + [f"e2|{q}" for q in DQ] + [f"e2|{k}" for k in KB] + ["m1"]
    n += [f"f2s|{f}" for f in FAMS] + [f"f2s|{q}" for q in DQ] + [f"nv|{f}" for f in FAMS] + [f"nv|{q}" for q in DQ]
    return n


def unit_feats(F, u, K):
    """phi vector of unit u at K (feature_names order)"""
    e = F.e2(u, K); f = F.fs(u, K); fa = fam_of(u); q = DQ[int(u.split(".")[1]) // 16]; kb = kbin(K)
    nv = F.maps["2.50"][u]["rows"] * F.maps["2.50"][u]["cols"] * 4.0 ** (-K) * 1e-9          # physics-free baseline: numel x 2^-2K
    v = [e] + [e * (fa == x) for x in FAMS] + [e * (q == x) for x in DQ] + [e * (kb == x) for x in KB] + [F.m1(u, K)]
    v += [f * (fa == x) for x in FAMS] + [f * (q == x) for x in DQ] + [nv * (fa == x) for x in FAMS] + [nv * (q == x) for x in DQ]
    return np.array(v, float)


E2F = [f"e2|{f}" for f in FAMS] + [f"e2|{q}" for q in DQ] + [f"e2|{k}" for k in KB]
MODELS = {                                                           # nested feature sets (names in feature_names)
    "M0_e2": ["e2"],
    "M1_e2fam": E2F,
    "M2_e2fam_m1": E2F + ["m1"],
    "M3_full": E2F + ["m1"] + [f"f2s|{f}" for f in FAMS] + [f"f2s|{q}" for q in DQ],
    "M4_f2s": [f"f2s|{f}" for f in FAMS] + [f"f2s|{q}" for q in DQ],
    "M5_m1": ["m1"],
    "M6_naive": [f"nv|{f}" for f in FAMS] + [f"nv|{q}" for q in DQ],
}


def band_pass(size):
    if 2.0 <= size <= 2.75: return "2.50"
    if 3.0 <= size <= 3.25: return "3.00"
    if 3.5 <= size <= 4.5: return "4.00"
    return None


def round_of(sl):
    for p in ("s173", "s186", "s190", "s195s", "s195c"):
        if sl.startswith(p): return p
    return "other"


def build_pairs(z, feats, units, min_docs=20):
    sl, size, don, stopped, K, t = z["slice"], z["size"], z["don"], z["stopped"], z["K"], z["t"]
    dk, dr = z["doc_kl"], z["doc_rows"]
    grp = defaultdict(list)
    for i in range(len(sl)):
        p = band_pass(float(size[i]))
        if p is None or p not in feats: continue
        grp[(sl[i], float(size[i]), int(don[i]))].append(i)
    cache = {}
    def phi(p, ui, k):
        key = (p, ui, round(float(k), 4))
        if key not in cache: cache[key] = unit_feats(feats[p], units[ui], float(k))
        return cache[key]
    out = []
    for (s, szv, dn), idx in grp.items():
        full = sorted([i for i in idx if not stopped[i]], key=lambda i: t[i])
        if not full: continue
        A = full[0]; p = band_pass(szv)
        for B in idx:
            if B == A: continue
            com = (dr[A] >= 0) & (dr[B] >= 0) & (dr[A] > 0)
            if com.sum() < min_docs: continue
            ch = np.nonzero(np.abs(K[A] - K[B]) > 1e-6)[0]
            if len(ch) == 0: continue
            x = sum(phi(p, ui, K[B][ui]) - phi(p, ui, K[A][ui]) for ui in ch)
            docs = np.nonzero(com)[0]; h = docs % 2 == 0
            kA = dk[A][docs]; kB = dk[B][docs]; rA = dr[A][docs]
            def lr(m): return math.log(max(kB[m].sum(), 1e-12) / max(kA[m].sum(), 1e-12))
            out.append({"A": int(A), "B": int(B), "slice": s, "round": round_of(s), "size": szv, "x": x / (kA.sum() / rA.sum()),
                        "xA": x / (kA[h].sum() / rA[h].sum()) if h.any() else None, "xB": x / (kA[~h].sum() / rA[~h].sum()) if (~h).any() else None,
                        "y": lr(np.ones(len(docs), bool)), "yA": lr(h) if h.any() else None, "yB": lr(~h) if (~h).any() else None,
                        "nch": int(len(ch)), "ndocs": int(len(docs)), "dbits": float(sum((K[B][ui] - K[A][ui]) for ui in ch))})
    return out


def ridge(X, y, lam, cols=None):
    """ridge on column-RMS-scaled features; weights >= 0 for every column but m1 (scipy lsq_linear on the ridge-augmented system)"""
    from scipy.optimize import lsq_linear
    sc = np.sqrt((X ** 2).mean(0)) + 1e-30; Xs = X / sc; p = X.shape[1]
    lo = np.array([-np.inf if (cols and cols[j] == "m1") else 0.0 for j in range(p)])
    A = np.vstack([Xs, math.sqrt(lam) * np.eye(p)]); b = np.concatenate([y, np.zeros(p)])
    w = lsq_linear(A, b, bounds=(lo, np.full(p, np.inf))).x
    return w / sc


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate(pairs, names, cols, lam):
    X = np.array([[p["x"][names.index(c)] for c in cols] for p in pairs]); y = np.array([p["y"] for p in pairs])
    rounds = sorted({p["round"] for p in pairs}); res = {"lam": lam, "by_round": {}}
    pred = np.zeros(len(y))
    for r in rounds:
        te = np.array([p["round"] == r for p in pairs]); tr = ~te
        if tr.sum() < 10 or te.sum() < 5: continue
        w = ridge(X[tr], y[tr], lam, cols); pred[te] = X[te] @ w
        res["by_round"][r] = {"n": int(te.sum()), "r2": float(1 - ((y[te] - pred[te]) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()), "spearman": spearman(pred[te], y[te])}
    ok = np.array([p["round"] in res["by_round"] for p in pairs]); res["_pred"] = pred; res["_ok"] = ok
    res["loro"] = {"n": int(ok.sum()), "r2": float(1 - ((y[ok] - pred[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()), "spearman": spearman(pred[ok], y[ok]),
                   "sign_acc": float(np.mean(np.sign(pred[ok]) == np.sign(y[ok])))}
    hv = [i for i, p in enumerate(pairs) if p["yA"] is not None and p["yB"] is not None]
    XA = np.array([[pairs[i]["xA"][names.index(c)] for c in cols] for i in hv]); XB = np.array([[pairs[i]["xB"][names.index(c)] for c in cols] for i in hv])
    yA = np.array([pairs[i]["yA"] for i in hv]); yB = np.array([pairs[i]["yB"] for i in hv])
    w = ridge(XA, yA, lam, cols); pB = XB @ w
    res["halves"] = {"n": len(hv), "r2_B": float(1 - ((yB - pB) ** 2).sum() / ((yB - yB.mean()) ** 2).sum()), "spearman_B": spearman(pB, yB),
                     "noise_ceiling_spearman_yA_yB": spearman(yA, yB)}
    w = ridge(X, y, lam, cols); res["w"] = dict(zip(cols, w.tolist()))
    std = X.std(0); res["contrib_std"] = dict(zip(cols, (np.abs(w) * std).tolist()))
    return res


def fit(a):
    maps = load_maps(a.maps); lf = f2s_model(a.f2s)
    feats = {}
    for p in a.prices.split(","):
        pr = json.load(open(p)); feats[pr["size"]] = Feat(pr, lf, maps)
    z = np.load(a.hist); units = list(z["units"])
    assert units == sorted(maps["2.50"]), "hist units != map units"
    pairs = build_pairs(z, feats, units)
    names = feature_names()
    preds = {}
    out = {"pairs": len(pairs), "by_round": {r: sum(p["round"] == r for p in pairs) for r in sorted({p["round"] for p in pairs})},
           "by_pass": {s: sum(band_pass(p["size"]) == s for p in pairs) for s in feats}, "models": {}}
    for nm, cols in MODELS.items():
        best = None
        for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
            r = evaluate(pairs, names, cols, lam)
            if best is None or r["loro"]["r2"] > best["loro"]["r2"]: best = r
        out["models"][nm] = {k: v for k, v in best.items() if not k.startswith("_")}; preds[nm] = best["_pred"]
        print(nm, json.dumps({"lam": best["lam"], "loro": best["loro"], "halves": best["halves"]}), flush=True)
    # f2s added once the gradient price is in: paired comparison M2 vs M3 on the leave-one-round-out squared errors (bootstrap over pairs grouped by slice)
    out["pick"] = max(("M1_e2fam", "M2_e2fam_m1", "M3_full"), key=lambda m: out["models"][m]["loro"]["r2"])      # PREREG amendment 2
    y = np.array([p["y"] for p in pairs]); sl = np.array([p["slice"] for p in pairs]); us = sorted(set(sl)); rng = np.random.default_rng(354)
    def dmse(m1, m2, idx): return float(((y[idx] - preds[m2][idx]) ** 2).mean() - ((y[idx] - preds[m1][idx]) ** 2).mean())
    out["paired_loro_mse_diff"] = {}
    for m1, m2 in (("M2_e2fam_m1", "M3_full"), ("M1_e2fam", "M2_e2fam_m1"), ("M6_naive", "M1_e2fam"), ("M6_naive", "M0_e2"), ("M4_f2s", "M3_full")):
        bs = []
        for _ in range(2000):                                    # bootstrap over slices (pairs of a slice share documents)
            pick = rng.choice(len(us), len(us)); idx = np.concatenate([np.nonzero(sl == us[i])[0] for i in pick]); bs.append(dmse(m1, m2, idx))
        out["paired_loro_mse_diff"][f"{m2} - {m1}"] = {"mse_diff": dmse(m1, m2, np.arange(len(y))), "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))],
                                                         "rel": dmse(m1, m2, np.arange(len(y))) / float(((y - preds[m1]) ** 2).mean())}
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez_compressed(a.out.replace(".json", "-pairs.npz"), x=np.array([p["x"] for p in pairs]), y=np.array([p["y"] for p in pairs]),
                        round=np.array([p["round"] for p in pairs]), slice=np.array([p["slice"] for p in pairs]), size=np.array([p["size"] for p in pairs]),
                        nch=np.array([p["nch"] for p in pairs]), names=np.array(names))


# ------------------------------------------------------------------------------------------------ knapsack
def knap(a):
    maps = load_maps(a.maps); lf = f2s_model(a.f2s); pr = json.load(open(a.prices)); F = Feat(pr, lf, maps)
    M = maps[a.size]; units = sorted(M); num = unit_numel(M)
    names = feature_names()
    if a.model == "e2only":
        w = {"e2": 1.0}
    else:
        w = json.load(open(a.fit))["models"][a.model]["w"]
    def price(u, K): return float(sum(w.get(n, 0.0) * v for n, v in zip(names, unit_feats(F, u, K))))
    Bstar = sum(num[u] * M[u]["rate"] for u in units)
    menu = {}
    for u in units:
        ks = M[u]["rate"]; lo = max(1.0, ks - 1.0); hi = min(7.0, ks + 1.0)
        ks_ = [lo + 0.125 * i for i in range(int(round((hi - lo) / 0.125)) + 1)]
        c = [price(u, K) for K in ks_]
        # lower convex hull in (bits, price): the greedy's steps
        pts = list(zip(ks_, c)); hull = []
        for p in pts:
            while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-1][0]) >= (p[1] - hull[-1][1]) * (hull[-1][0] - hull[-2][0]): hull.pop()
            hull.append(p)
        menu[u] = hull
    cur = {u: 0 for u in units}; bits = sum(num[u] * menu[u][0][0] for u in units)
    import heapq
    hp = []
    def push(u):
        i = cur[u]
        if i + 1 < len(menu[u]):
            (k0, c0), (k1, c1) = menu[u][i], menu[u][i + 1]
            heapq.heappush(hp, ((c1 - c0) / (num[u] * (k1 - k0)), u, i))
    for u in units: push(u)
    while hp:
        g, u, i = heapq.heappop(hp)
        if cur[u] != i: continue
        k0, k1 = menu[u][i][0], menu[u][i + 1][0]
        if g >= 0: break
        if bits + num[u] * (k1 - k0) > Bstar: continue
        bits += num[u] * (k1 - k0); cur[u] = i + 1; push(u)
    pick = {u: menu[u][cur[u]][0] for u in units}
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.size}-{a.model}"
    lines = [f"{k}\t{pick[u]:g}" for u in units for k in M[u]["keys"]]
    open(f"{a.out}/{tag}_full_K.tsv", "w").write("\n".join(lines) + "\n")
    dist = sum(num[u] * abs(pick[u] - M[u]["rate"]) for u in units)
    byfam = defaultdict(lambda: [0.0, 0.0]); bydep = defaultdict(lambda: [0.0, 0.0])
    for u in units:
        byfam[fam_of(u)][0] += num[u] * M[u]["rate"]; byfam[fam_of(u)][1] += num[u] * pick[u]
        d = int(u.split(".")[1]) // 16; bydep[d][0] += num[u] * M[u]["rate"]; bydep[d][1] += num[u] * pick[u]
    js = {"size": a.size, "model": a.model, "w": w, "bits": bits, "Bstar": Bstar, "units_changed": sum(abs(pick[u] - M[u]["rate"]) > 1e-9 for u in units),
          "byte_distance_bits": dist, "byte_distance_frac": dist / Bstar, "pred_price_change": sum(price(u, pick[u]) - price(u, M[u]["rate"]) for u in units),
          "meanK_by_family": {f: [v[0] / sum(num[u] for u in units if fam_of(u) == f), v[1] / sum(num[u] for u in units if fam_of(u) == f)] for f, v in byfam.items()},
          "meanK_by_depth16": {str(d * 16): [v[0] / sum(num[u] for u in units if int(u.split(".")[1]) // 16 == d), v[1] / sum(num[u] for u in units if int(u.split(".")[1]) // 16 == d)] for d, v in bydep.items()},
          "at_menu_edge": sum(abs(abs(pick[u] - M[u]["rate"]) - 1.0) < 1e-9 for u in units), "pick": pick}
    json.dump(js, open(f"{a.out}/{tag}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in js.items() if k != "pick"}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("prices", "fit", "knap"))
    ap.add_argument("--size"); ap.add_argument("--npz"); ap.add_argument("--maps"); ap.add_argument("--out"); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--spike", type=float, default=100.0)
    ap.add_argument("--prices"); ap.add_argument("--hist"); ap.add_argument("--f2s"); ap.add_argument("--fit"); ap.add_argument("--model")
    a = ap.parse_args()
    {"prices": prices, "fit": fit, "knap": knap}[a.cmd](a)
