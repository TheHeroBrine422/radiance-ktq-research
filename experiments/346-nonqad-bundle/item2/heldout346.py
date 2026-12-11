#!/usr/bin/env python3
"""heldout346.py STATS.npz OUT.json (w346 item 2a) -- held-out check of per-expert K allocation on real routing (collect346.py: first 4 layers of Qwen3.5-35B-A3B, the Qwen4-35B-A3B
geometry, ~1M tokens of xcorp-v1). Pre-registered rule (written before the stats were read): per-expert K "pays for quality" only if the held-out kept gain >= 50 % of the in-sample gain.
  weights:  usage model  u_e = N_e (routed tokens)             -- w333 / #319's model
            energy model E_e = sum w^2 |y|^2 (router weight squared x expert output energy) -- the error energy a relative weight error of expert e injects (carries sensitivity beyond usage)
  loss(K)  = sum_e wgt_e 4^-K_e at equal mean K per layer (equal file bytes); free per-expert K by water-filling (K_e = Kbar + 0.5 log2(wgt_e / geomean), clipped [1, 6]);
  B buckets = contiguous groups of the weight-sorted experts (equal-count cuts; B = 2, 3, 4), K per bucket by water-filling on the bucket sums.
  Splits: documents into halves A / B (20 seeded random 50/50 splits; plus one cross-domain split: A = web / books / chat / qa / encyclopedic / legal / science / math, B = code / agentic / tools /
  reasoning / multilingual). Choose the allocation on A's statistics, score on A (in-sample) and on B (held-out) with the SAME weight model, and also score the usage-chosen allocation by B's energy.
  gain = 1 - loss(alloc) / loss(uniform) on the scoring half; kept share = gain / gain_free(oracle on that half); held-out / in-sample = gain_B / gain_A (the rule's ratio).
Also reported: read bytes of the allocation per routed token (sum N_e b(K_e) / uniform) on the scoring half, the rank correlation of the weights across halves, top-16 overlap."""
import json, sys
import numpy as np
Z = np.load(sys.argv[1], allow_pickle=True); OUT = sys.argv[2]
n, Ew = Z["n"], Z["Ew"]; cat = Z["cat"]; D, L, E = n.shape
import os
WR = np.load(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "wrms-L4.npz")) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "wrms-L4.npz")) else None
Ex = Z["Ex"] * (WR["gu"][None] ** 2) if WR is not None else None     # input-energy model: sum |x|^2 x rms(W_gate_up)^2 (error energy of the gate / up matrices; down omitted: its activation energy was not recorded)
rng = np.random.default_rng(346)
def wf(w, cnt, Kbar, lo=1.0, hi=6.0):
    """K_g minimizing sum w_g 4^-K_g s.t. sum cnt_g K_g = Kbar * sum cnt_g, K in [lo, hi]; returns K_g"""
    w = np.maximum(w, 1e-30); free = np.ones(len(w), bool); K = np.zeros(len(w))
    for _ in range(50):
        c = cnt[free]; tot = Kbar * cnt.sum() - (K[~free] * cnt[~free]).sum()
        lg = 0.5 * np.log2(w[free]); mu = (tot - (c * lg).sum()) / c.sum()          # K_g = mu + 0.5 log2 w_g (unconstrained in the free set)
        Kf = mu + lg; K[free] = Kf; bad = (Kf < lo) | (Kf > hi)
        if not bad.any(): break
        idx = np.where(free)[0][bad]; K[idx] = np.where(Kf[bad] < lo, lo, hi); free[idx] = False
    return K
def alloc(w, B, Kbar):
    """equal-count contiguous buckets over the weight-sorted experts; B = 0: free per-expert; B = 1: uniform. returns K per expert"""
    if B == 1: return np.full(len(w), Kbar)
    if B == 0: return wf(w, np.ones(len(w)), Kbar)
    o = np.argsort(-w); cuts = np.linspace(0, len(w), B + 1).astype(int); K = np.zeros(len(w))
    sums = np.array([w[o[cuts[i]:cuts[i + 1]]].sum() for i in range(B)]); cnt = np.diff(cuts).astype(float)
    Kb = wf(sums / cnt, cnt, Kbar)              # per-expert weight of a bucket = its mean; loss = sum_e w_e 4^-K_b = sums * 4^-Kb
    for i in range(B): K[o[cuts[i]:cuts[i + 1]]] = Kb[i]
    return K
def loss(w, K): return float((np.maximum(w, 0) * 4.0 ** (-K)).sum())
def stat(idxA, idxB, Kbar, Bs=(0, 2, 3, 4)):
    NA, NB = n[idxA].sum(0), n[idxB].sum(0); EA, EB = Ew[idxA].sum(0), Ew[idxB].sum(0)       # [L, E]
    res = {}
    models = [("usage", NA, NB), ("energy", EA, EB)] + ([("inenergy", Ex[idxA].sum(0), Ex[idxB].sum(0))] if Ex is not None else [])
    for model, WA, WB in models:
        for B in Bs:
            gi, go, go_or, ri, ro = [], [], [], [], []
            for l in range(L):
                K = alloc(WA[l], B, Kbar); K0 = np.full(E, Kbar)
                lu_A, lu_B = loss(WA[l], K0), loss(WB[l], K0)
                gi.append(1 - loss(WA[l], K) / lu_A); go.append(1 - loss(WB[l], K) / lu_B)
                Kor = alloc(WB[l], B, Kbar); go_or.append(1 - loss(WB[l], Kor) / lu_B)       # the oracle: bucketed on B itself
                bytes_uni = (NB[l] * Kbar).sum(); ro.append((NB[l] * K).sum() / bytes_uni)
            res[f"{model}_B{B}"] = {"gain_in": float(np.mean(gi)), "gain_out": float(np.mean(go)), "gain_out_oracle": float(np.mean(go_or)), "ratio_out_in": float(np.mean(go) / np.mean(gi)) if np.mean(gi) > 0 else None,
                                    "read_bytes_ratio": float(np.mean(ro)), "per_layer_gain_out": [float(x) for x in go]}
    # usage-chosen allocation scored by the energy truth (how much of the usage model's pick survives sensitivity)
    for B in Bs:
        go = []
        for l in range(L):
            K = alloc(NA[l], B, Kbar); go.append(1 - loss(EB[l], K) / loss(EB[l], np.full(E, Kbar)))
        res[f"usagepick_scored_by_energy_B{B}"] = {"gain_out": float(np.mean(go))}
    def spearmanr(a, b):
        ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float); return (np.corrcoef(ra, rb)[0, 1],)
    res["spearman_energy_AB"] = [float(spearmanr(EA[l], EB[l])[0]) for l in range(L)]; res["spearman_usage_AB"] = [float(spearmanr(NA[l], NB[l])[0]) for l in range(L)]
    res["top16_overlap_energy"] = [len(set(np.argsort(-EA[l])[:16]) & set(np.argsort(-EB[l])[:16])) / 16 for l in range(L)]
    res["top16_overlap_usage"] = [len(set(np.argsort(-NA[l])[:16]) & set(np.argsort(-NB[l])[:16])) / 16 for l in range(L)]
    res["energy_spread_cv"] = [float(np.std(np.log(np.maximum((EA[l] + EB[l]) / np.maximum(NA[l] + NB[l], 1), 1e-30)))) for l in range(L)]   # std of log(E/N): the sensitivity spread beyond usage
    return res
out = {"docs": int(D), "tokens": int(Z["ntok"].sum()), "layers": int(L), "experts": int(E), "splits": {}}
for Kbar in (2.0, 3.0, 4.0):
    reps = []
    for s in range(20):
        perm = rng.permutation(D); A, Bh = perm[: D // 2], perm[D // 2:]; reps.append(stat(A, Bh, Kbar))
    agg = {}
    for key in reps[0]:
        if isinstance(reps[0][key], dict):
            agg[key] = {k: (float(np.mean([r[key][k] for r in reps])) if not isinstance(reps[0][key][k], list) else None) for k in reps[0][key] if k != "per_layer_gain_out"}
            agg[key]["ratio_out_in_sd"] = float(np.std([r[key]["ratio_out_in"] for r in reps])) if reps[0][key].get("ratio_out_in") is not None else None
            agg[key]["ratio_out_in_min"] = float(np.min([r[key]["ratio_out_in"] for r in reps])) if reps[0][key].get("ratio_out_in") is not None else None
        else: agg[key] = [float(np.mean([r[key][l] for r in reps])) for l in range(L)]
    # cross-domain
    ca = np.array([c in ("web", "books", "chat", "qa", "encyclopedic", "legal", "science", "math") for c in cat]); xs = stat(np.where(ca)[0], np.where(~ca)[0], Kbar); xs2 = stat(np.where(~ca)[0], np.where(ca)[0], Kbar)
    out["splits"][f"K{Kbar:g}"] = {"random_halves_mean_of_20": agg, "cross_domain_A_to_B": {k: v for k, v in xs.items() if isinstance(v, dict)}, "cross_domain_B_to_A": {k: v for k, v in xs2.items() if isinstance(v, dict)},
                                   "cross_domain_sizes": [int(ca.sum()), int((~ca).sum())]}
json.dump(out, open(OUT, "w"), indent=1)
for Kbar, v in out["splits"].items():
    print(f"== {Kbar}: random halves (mean of 20), per-layer mean over {L} layers")
    for key, x in v["random_halves_mean_of_20"].items():
        if isinstance(x, dict) and "gain_in" in x:
            print(f"  {key:34s} gain in {x['gain_in']:.3f} out {x['gain_out']:.3f} (oracle {x['gain_out_oracle']:.3f}) out/in {x['ratio_out_in']:.3f} (sd {x['ratio_out_in_sd']:.3f}, min {x['ratio_out_in_min']:.3f}) read bytes x{x['read_bytes_ratio']:.3f}")
        elif isinstance(x, dict): print(f"  {key:34s} gain_out {x['gain_out']:.3f}")
    for k in ("spearman_energy_AB", "spearman_usage_AB", "top16_overlap_energy", "top16_overlap_usage", "energy_spread_cv"): print(f"  {k}: {np.round(v['random_halves_mean_of_20'][k], 3).tolist()}")
    for dirn in ("cross_domain_A_to_B", "cross_domain_B_to_A"):
        print(f"  {dirn}:", {k: (round(x['gain_in'], 3), round(x['gain_out'], 3), round(x['ratio_out_in'], 3)) for k, x in v[dirn].items() if 'gain_in' in x and k.endswith(('B0', 'B3'))})
