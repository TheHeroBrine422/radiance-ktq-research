#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""replay358.py (w358, INDEX #346; rules in PREREG.md) -- how well would a prior have ordered the moves the V3 search actually proposed?

  replay358.py feats  --moves moves358.npz --in IN_DIR --out feats358.npz     (features x of every banded move: Delta phi / ref KL per row, fit354's 45 features)
  replay358.py score  --moves moves358.npz --feats feats358.npz --in IN_DIR --out results358.json [--boot 2000]

Priors (predicted change of log KL, ranked ascending): a M1 (LORO-fitted NNLS ridge), b e2 unweighted, c f2s unweighted, c2 M4 (LORO), d M6 naive (LORO), d0 naive unweighted,
e random, f the search's submission order, g the search's own pred_logr, h rank-average(b, c, d0), h2 rank-average(b, c, d0, g)."""
import argparse, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fit354 as F  # noqa: E402

BANDS = {"2.50": (2.0, 2.75), "3.00": (3.0, 3.25)}
ROUNDS = ("s173", "s186", "s190", "s195s")
NUMEL = None                                                         # per-unit numel (set in score)
LAMS = {"2.50": {"M1_e2fam": 10.0, "M4_f2s": 100.0, "M6_naive": 100.0}, "3.00": {"M1_e2fam": 1000.0, "M4_f2s": 1000.0, "M6_naive": 1000.0}}


def feats(a):
    z = dict(np.load(a.moves)); units = list(z["units"]); maps = F.load_maps(f"{a.inp}/maps"); lf = F.f2s_model(f"{a.inp}/f2s")
    assert units == sorted(maps["2.50"]), "units != map units"
    Fe = {s: F.Feat(json.load(open(f"{a.inp}/prices-{s}.json")), lf, maps) for s in BANDS}
    n = len(z["tag"]); X = np.full((n, 45), np.nan); cache = {}
    def phi(s, ui, k):
        key = (s, ui, round(float(k), 4))
        if key not in cache: cache[key] = F.unit_feats(Fe[s], units[ui], float(k))
        return cache[key]
    for i in range(n):
        s = next((s for s, (lo, hi) in BANDS.items() if lo <= z["size"][i] <= hi), None)
        if s is None: continue
        ch = np.nonzero(np.abs(z["K"][i] - z["Kref"][i]) > 1e-6)[0]
        if len(ch) == 0: continue
        x = sum(phi(s, ui, z["K"][i][ui]) - phi(s, ui, z["Kref"][i][ui]) for ui in ch)
        X[i] = x / z["klref"][i]
    np.savez_compressed(a.out, x=X, names=np.array(F.feature_names()))
    print("featurised", int((~np.isnan(X[:, 0])).sum()), "moves; cache", len(cache))


def order_of(v, rng):                                                # indices in ascending v, ties random
    return np.lexsort((rng.permutation(len(v)), v))


def loro_weights(pairs, names, cols, lam, rnd):
    X = np.array([[x[names.index(c)] for c in cols] for x in pairs["x"]]); y = pairs["y"]
    excl = ("s195s", "s195c") if rnd == "s195s" else (rnd,)
    tr = ~np.isin(pairs["round"], excl)
    w = F.ridge(X[tr], y[tr], lam, cols)
    return w


def priors_for(band, z, X, names, inp, idx):
    """score arrays (len(idx)) per prior for the moves idx of one band"""
    pairs = np.load(f"{inp}/fit-{band}-pairs.npz", allow_pickle=True); pn = [str(s) for s in pairs["names"]]; assert pn == names
    sc = {}; x = X[idx]; rd = z["round"][idx]
    cols = {"a_M1": F.MODELS["M1_e2fam"], "c2_M4": F.MODELS["M4_f2s"], "d_M6": F.MODELS["M6_naive"]}
    lamk = {"a_M1": "M1_e2fam", "c2_M4": "M4_f2s", "d_M6": "M6_naive"}
    for nm, cl in cols.items():
        s = np.zeros(len(idx))
        for r in ROUNDS:
            w = loro_weights(pairs, names, cl, LAMS[band][lamk[nm]], r); m = rd == r
            if m.any(): s[m] = x[m][:, [names.index(c) for c in cl]] @ w
        sc[nm] = s
    ix = lambda cs: [names.index(c) for c in cs]
    sc["b_e2"] = x[:, names.index("e2")]
    sc["c_f2s"] = x[:, ix([f"f2s|{f}" for f in F.FAMS])].sum(1)
    sc["d0_naive"] = x[:, ix([f"nv|{f}" for f in F.FAMS])].sum(1)
    sc["f_search"] = z["order"][idx].astype(float)
    sc["j_nchanged"] = -np.abs(z["K"][idx] - z["Kref"][idx]).__gt__(1e-6).sum(1).astype(float)        # post-hoc control: bigger moves first (number of changed units)
    sc["j_bytes"] = -(np.abs(z["K"][idx] - z["Kref"][idx]) * NUMEL).sum(1)                              # post-hoc control: bigger moves first (sum numel |dK|)
    sc["g_pred"] = z["pred"][idx]
    return sc


def batch_rank_avg(scores, bidx, parts, rng):
    """within each batch, rank-average of several score arrays"""
    out = np.zeros(len(bidx))
    for b in np.unique(bidx):
        m = np.nonzero(bidx == b)[0]; r = np.zeros(len(m))
        for s in parts: r += np.argsort(np.argsort(s[m] + 1e-18 * rng.random(len(m)), kind="stable"), kind="stable")
        out[m] = r / len(parts)
    return out


def metrics(ordr_by_prior, labI, gI, ps=(0.1, 0.2, 0.5)):
    """per-batch statistics for one label vector labI / gain vector gI (over the set's moves); ordr_by_prior[p][b] = positions of batch b's moves in the prior's order"""
    res = {}
    for pn, orders in ordr_by_prior.items():
        rows = []
        for b, o in orders.items():
            l = labI[o]; g = gI[o]; n = len(o); imp = int(l.sum())
            h = [int(l[: max(1, int(round(p * n)))].sum()) for p in ps]; kb = [max(1, int(round(p * n))) / n for p in ps]
            pos = np.nonzero(l)[0] + 1
            cg = np.cumsum(g); tot = cg[-1] if n else 0.0
            n50 = int(np.searchsorted(cg, 0.5 * tot - 1e-15) + 1) if tot > 0 else np.nan
            n80 = int(np.searchsorted(cg, 0.8 * tot - 1e-15) + 1) if tot > 0 else np.nan
            g20 = cg[max(1, int(round(0.2 * n))) - 1] / tot if tot > 0 else np.nan
            rows.append((n, imp, *h, *kb, pos[0] if imp else np.nan, float(np.median(pos)) if imp else np.nan, (pos[0] / n) if imp else np.nan, n50, n80, g20, tot))
        res[pn] = np.array(rows, float)
    return res


COLS = ["n", "imp", "h10", "h20", "h50", "k10", "k20", "k50", "first", "med", "firstfrac", "n50", "n80", "g20", "gtot"]


def pooled(R, sel=None):
    """pooled statistics from the per-batch table R (batches x COLS)"""
    if sel is not None: R = R[sel]
    ci = lambda c: COLS.index(c); imp = R[:, 1]; S = imp.sum()
    out = {"batches": int(len(R)), "moves": int(R[:, 0].sum()), "improving": int(S)}
    for p, h, k in (("10", "h10", "k10"), ("20", "h20", "k20"), ("50", "h50", "k50")):
        out[f"recall@{p}"] = float(R[:, ci(h)].sum() / S) if S else np.nan
        out[f"random@{p}"] = float((R[:, ci(k)] * imp).sum() / S) if S else np.nan
    m = imp > 0
    out["first"] = float(np.nanmean(R[m, ci("first")])) if m.any() else np.nan
    out["first_frac"] = float(np.nanmean(R[m, ci("firstfrac")])) if m.any() else np.nan
    out["median_pos"] = float(np.nanmean(R[m, ci("med")])) if m.any() else np.nan
    g = ~np.isnan(R[:, ci("n50")])
    out["N50_sum"] = float(R[g, ci("n50")].sum()); out["N80_sum"] = float(R[g, ci("n80")].sum()); out["n_gain_batches"] = int(g.sum())
    out["gain_share@20"] = float(np.nansum(R[g, ci("g20")] * R[g, ci("gtot")]) / R[g, ci("gtot")].sum()) if g.any() else np.nan
    return out


def boot(Rs, names, ref, fn, B, rng):
    """90 % batch-bootstrap CI of fn(R_prior) - fn(R_ref) for every prior; Rs[prior] = per-batch table (same batch order)"""
    nb = len(next(iter(Rs.values()))); out = {}
    idxs = [rng.integers(0, nb, nb) for _ in range(B)]
    for pn in names:
        d = np.array([fn(Rs[pn][ix]) - fn(Rs[ref][ix]) for ix in idxs])
        out[pn] = [float(np.nanquantile(d, 0.05)), float(np.nanquantile(d, 0.95))]
    return out


def rec20(R):
    s = R[:, 1].sum(); return R[:, COLS.index("h20")].sum() / s if s else np.nan


def firstf(R):
    m = R[:, 1] > 0; return np.nanmean(R[m, COLS.index("first")]) if m.any() else np.nan


def medf(R):
    m = R[:, 1] > 0; return np.nanmean(R[m, COLS.index("med")]) if m.any() else np.nan


def n80f(R):
    g = ~np.isnan(R[:, COLS.index("n80")]); return R[g, COLS.index("n80")].sum() / max(1, R[g, 0].sum())


def score(a):
    z = dict(np.load(a.moves)); X = np.load(a.feats)["x"]; names = [str(s) for s in np.load(a.feats)["names"]]
    rng = np.random.default_rng(358); out = {"prereg": "PREREG.md", "sets": {}}
    global NUMEL
    mp = F.load_maps(f"{a.inp}/maps")["2.50"]; NUMEL = np.array([mp[u]["rows"] * mp[u]["cols"] for u in [str(x) for x in z["units"]]], float)
    bits = (np.abs(z["K"] - z["Kref"]) * NUMEL).sum(1); qs = np.quantile(bits[bits > 0], [1 / 3, 2 / 3])
    lab_full = (z["z"] <= -1).astype(int); eff = z["z"] * z["se"]
    labs = {"z<=-1": lab_full, "z<=-2": (z["z"] <= -2).astype(int), "accepted": np.isin(z["decision"], ("accept", "join", "tentative")).astype(int),
            "eff<0": ((eff < 0) & np.isfinite(eff)).astype(int)}
    zA, zB = z["zA"], z["zB"]
    groups = {"all": np.ones(len(z["tag"]), bool), "local(pair/block/explore)": np.isin(z["kind"], ("pair", "block", "explore")), "manual": z["kind"] == "manual",
              "global(partial/solve/thompson)": np.isin(z["kind"], ("partial", "solve", "thompson")),
              "size-T1 (smallest third by sum numel|dK|; post-hoc)": (bits > 0) & (bits <= qs[0]), "size-T2 (post-hoc)": (bits > qs[0]) & (bits <= qs[1]), "size-T3 (largest; post-hoc)": bits > qs[1]}
    for setname, band, with_head in (("P", "2.50", False), ("S", "3.00", False), ("P+head", "2.50", True), ("S+head", "3.00", True)):
        lo, hi = BANDS[band]; moved = np.abs(z["K"] - z["Kref"]).sum(1) > 0
        base = (z["size"] >= lo) & (z["size"] <= hi) & moved & ((z["other"] == "") if not with_head else True)
        idx0 = np.nonzero(base & ~np.isnan(X[:, 0]))[0]              # head moves: the prior prices the trunk part only
        sc = priors_for(band, z, X, names, a.inp, idx0)
        out["sets"][setname] = {}
        for gname, gm in groups.items():
            idx = idx0[gm[idx0]]
            if len(idx) < 10: continue
            sel = gm[idx0]; S = {k: v[sel] for k, v in sc.items()}
            bkey = np.array([f"{z['batch'][i]}" for i in idx]); ub = np.unique(bkey); bidx = np.searchsorted(ub, bkey)
            S["h_comb"] = batch_rank_avg(S, bidx, [S["b_e2"], S["c_f2s"], S["d0_naive"]], rng)
            S["h2_comb+g"] = batch_rank_avg(S, bidx, [S["b_e2"], S["c_f2s"], S["d0_naive"], S["g_pred"]], rng)
            rnd_of_batch = np.array([z["round"][idx][bidx == b][0] for b in range(len(ub))])
            members = [np.nonzero(bidx == b)[0] for b in range(len(ub))]
            orders = {pn: {b: members[b][order_of(S[pn][members[b]], rng)] if pn != "e_random" else members[b][rng.permutation(len(members[b]))] for b in range(len(ub))}
                      for pn in list(S) + ["e_random"]}
            names_p = list(orders)
            entry = {"n_moves": int(len(idx)), "n_batches": int(len(ub)), "label_variants": {}}
            for lname, lv in list(labs.items()) + [("A:z<=-1", (zA <= -1).astype(int)), ("B:z<=-1", (zB <= -1).astype(int))]:
                labI = lv[idx]; gI = np.where(labI == 1, np.maximum(0, -eff[idx]), 0.0)
                Rs = metrics({k: v for k, v in orders.items() if k != "e_random"}, labI, gI)
                Rs["e_random"] = np.nanmean([metrics({"r": {b: members[b][rng.permutation(len(members[b]))] for b in range(len(ub))}}, labI, gI)["r"] for _ in range(200)], axis=0)
                ent = {pn: pooled(Rs[pn]) for pn in names_p}
                if lname == "z<=-1":
                    for ref in ("d_M6", "f_search", "e_random"):
                        for pn, ciV in boot(Rs, names_p, ref, rec20, a.boot, rng).items(): ent[pn][f"recall@20-minus-{ref}_ci90"] = ciV; ent[pn][f"recall@20-minus-{ref}"] = float(rec20(Rs[pn]) - rec20(Rs[ref]))
                    for pn, ciV in boot(Rs, names_p, "f_search", n80f, a.boot, rng).items(): ent[pn]["N80perMove-minus-f_ci90"] = ciV
                    for pn, ciV in boot(Rs, names_p, "f_search", firstf, a.boot, rng).items(): ent[pn]["first-minus-f"] = float(firstf(Rs[pn]) - firstf(Rs["f_search"])); ent[pn]["first-minus-f_ci90"] = ciV
                    for pn, ciV in boot(Rs, names_p, "f_search", medf, a.boot, rng).items(): ent[pn]["median_pos-minus-f"] = float(medf(Rs[pn]) - medf(Rs["f_search"])); ent[pn]["median_pos-minus-f_ci90"] = ciV
                    for pn in names_p:                                # recall CI itself
                        d = [rec20(Rs[pn][ix]) for ix in [rng.integers(0, len(ub), len(ub)) for _ in range(a.boot)]]
                        ent[pn]["recall@20_ci90"] = [float(np.nanquantile(d, 0.05)), float(np.nanquantile(d, 0.95))]
                    # by round
                    ent["_by_round"] = {}
                    for r in ROUNDS:
                        sl = rnd_of_batch == r
                        if sl.sum() == 0: continue
                        ent["_by_round"][r] = {pn: pooled(Rs[pn], sl) for pn in names_p}
                entry["label_variants"][lname] = ent
                if lname in ("A:z<=-1", "B:z<=-1"):                 # round-halves for the rule
                    half = lname[0]; entry.setdefault("round_halves", {})
                    for r in ROUNDS:
                        sl = rnd_of_batch == r
                        if sl.sum() < 3 or Rs["d_M6"][sl, 1].sum() == 0: continue
                        sub = {pn: Rs[pn][sl] for pn in names_p}; cell = {}
                        for pn in names_p:
                            cell[pn] = {"recall@20": float(rec20(sub[pn])), "improving": int(sub[pn][:, 1].sum())}
                        for ref in ("d_M6", "f_search"):
                            for pn, ciV in boot(sub, names_p, ref, rec20, a.boot, rng).items(): cell[pn][f"minus_{ref}_ci90"] = ciV; cell[pn][f"minus_{ref}"] = float(rec20(sub[pn]) - rec20(sub[ref]))
                        entry["round_halves"][f"{r}-{half}"] = cell
            # report-only: within-batch Spearman of the prior's predicted change vs the measured effect (z * se of the search's decision), batches with >= 5 moves,
            # mean over batches (weighted by n), batch-bootstrap CI; plus the label noise ceiling (order by half A's z, read on half B's labels and vice versa)
            effI = eff[idx]; rc = {}
            for pn in [p for p in S if p not in ("f_search", "j_nchanged", "j_bytes")]:
                cs = []
                for b in range(len(ub)):
                    m = members[b]
                    if len(m) < 5 or not np.isfinite(effI[m]).all(): cs.append((np.nan, 0)); continue
                    cs.append((F.spearman(S[pn][m], effI[m]), len(m)))
                cs = np.array(cs); okb = ~np.isnan(cs[:, 0])
                wm = lambda c: float((c[:, 0][~np.isnan(c[:, 0])] * c[:, 1][~np.isnan(c[:, 0])]).sum() / c[:, 1][~np.isnan(c[:, 0])].sum())
                bs = [wm(cs[ix]) for ix in [rng.integers(0, len(ub), len(ub)) for _ in range(a.boot)] if (~np.isnan(cs[ix][:, 0])).any()]
                rc[pn] = {"spearman_mean": wm(cs), "ci90": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))], "batches_used": int(okb.sum())}
            entry["rank_corr_vs_effect"] = rc
            labA, labB = (zA[idx] <= -1).astype(int), (zB[idx] <= -1).astype(int); gz = np.zeros(len(idx))
            ceil = []
            for sc_, lb_ in ((zA[idx], labB), (zB[idx], labA)):
                ordc = {b: members[b][order_of(np.nan_to_num(sc_[members[b]], nan=0.0), rng)] for b in range(len(ub))}
                Rc = metrics({"c": ordc}, lb_, gz)["c"]; ceil.append(rec20(Rc))
            entry["noise_ceiling_recall@20_AtoB_BtoA"] = [float(c) for c in ceil]
            entry["by_size"] = {}
            sz_of_batch = np.array([float(u.split("|")[0]) for u in ub])
            labI = (z["z"][idx] <= -1).astype(int)
            RsZ = metrics({k: v for k, v in orders.items() if k != "e_random"}, labI, np.zeros(len(idx)))
            for szv in sorted(set(sz_of_batch)):
                sl = sz_of_batch == szv; entry["by_size"][f"{szv:g}"] = {pn: pooled(RsZ[pn], sl) for pn in RsZ if pn in ("a_M1", "b_e2", "c_f2s", "d_M6", "f_search", "h_comb")}
            out["sets"][setname][gname] = entry
            print(setname, gname, len(idx), len(ub), flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=lambda o: None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("feats", "score")); ap.add_argument("--moves"); ap.add_argument("--in", dest="inp"); ap.add_argument("--out")
    ap.add_argument("--feats"); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); {"feats": feats, "score": score}[a.cmd](a)
