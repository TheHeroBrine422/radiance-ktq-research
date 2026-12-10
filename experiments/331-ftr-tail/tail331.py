#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""tail331.py -- which half-A documents get worse under FTR arms (w316 / w323 reads), do they recur, and what they share.

Input: raw/w331raw.json (fetched from box2 by fetch331.sh: per-document kl_sum / rows of every half-A read of w316 + w323, and the
half-A rows of the pools314 metadata). Output: a markdown report on stdout + out/tail331.json.
Per document i and arm X: r_i = kl_X / kl_base (base = shipped 2.50, w323 base2.50 read; == w316 base-base). Scored rows only (the reads
already apply the gen mask)."""
import json, sys, re, itertools, collections
import numpy as np
from scipy.stats import spearmanr

RAW = sys.argv[1] if len(sys.argv) > 1 else "raw/w331raw.json"
d = json.load(open(RAW)); R = d["reads"]; META = d["meta"]
POOLS = ("cx", "xc")


def doc_kl(key):
    return {int(i): v for i, v in R[key]["docs"].items()}


def arm_list():
    arms = collections.OrderedDict()
    for k in sorted(R):
        w, a, s = k.split("/")
        arms.setdefault(f"{w}/{a}", set()).add(s)
    return [a for a, s in arms.items() if {"cxA", "xcA"} <= s]


ARMS = arm_list()
BASE = "w323/base2.50"
REFS_SEED = ["w323/mix2.50-on-s1", "w323/mix2.50-off-s0", "w323/mix2.50-off-s1"]      # plain re-encodes (on-s0 == shipped bytes)
REFS_CTL = [a for a in ARMS if a.endswith("-ctl")]                                     # shipped + bf16 window, nothing trained
FTR_RQ = [a for a in ARMS if a.endswith("-rq")]
FTR_DENSE = [a for a in ARMS if a.endswith("-dense")]


def ratios(arm, pool):
    a = doc_kl(f"{BASE}/{pool}A"); b = doc_kl(f"{arm}/{pool}A"); ids = sorted(a)
    assert sorted(b) == ids, arm
    A = np.array([a[i][0] for i in ids]); B = np.array([b[i][0] for i in ids])
    return ids, np.log(B / A)


def lang(m):
    s = m["source"]
    x = re.search(r"/([a-z]{3}_[A-Z][a-z]{3})", s)
    if x: return x.group(1)
    return "eng?" if m["category"] != "multilingual" else "multi?"


def main():
    out = {}
    print("# tail331 report\n")
    # identity check: w316 base == w323 base
    for p in POOLS:
        x, y = doc_kl(f"{BASE}/{p}A"), doc_kl(f"w316/base-base/{p}A")
        print(f"- base check {p}: max |w316 base - w323 base| / kl = {max(abs(x[i][0] - y[i][0]) / x[i][0] for i in x):.2e}")
        z = doc_kl(f"w323/mix2.50-on-s0/{p}A")
        print(f"- on-s0 (refit-on seed 0 = shipped bytes) vs base {p}: max rel {max(abs(x[i][0] - z[i][0]) / x[i][0] for i in x):.2e}")
    print(f"\narms: {len(FTR_RQ)} rq, {len(FTR_DENSE)} dense, {len(REFS_CTL)} ctl, seed refs {REFS_SEED}\n")
    for p in POOLS:
        ids, _ = ratios(FTR_RQ[0], p); n = len(ids)
        Lrq = np.array([ratios(a, p)[1] for a in FTR_RQ]); Lde = np.array([ratios(a, p)[1] for a in FTR_DENSE])
        Lseed = np.array([ratios(a, p)[1] for a in REFS_SEED]); Lctl = np.array([ratios(a, p)[1] for a in REFS_CTL])
        base = doc_kl(f"{BASE}/{p}A"); m = META[p]
        rows = np.array([base[i][1] for i in ids]); tok = np.array([base[i][2] for i in ids])
        klr = np.array([base[i][0] / base[i][1] for i in ids])
        print(f"## pool {p}A ({n} docs)\n")
        # 1. blow-up counts
        def cnt(L, t): return (L > np.log(t)).sum(0)
        b15, b12 = cnt(Lrq, 1.5), cnt(Lrq, 1.2)
        print(f"- rq arms: docs > 1.5x per arm: mean {np.mean((Lrq > np.log(1.5)).sum(1)):.1f}, max {(Lrq > np.log(1.5)).sum(1).max()}; "
              f"docs ever > 1.5x in any rq arm: {(b15 > 0).sum()}; > 1.5x in >= 25 % of rq arms: {(b15 >= 0.25 * len(FTR_RQ)).sum()}")
        for nm, L in (("seed refs", Lseed), ("ctl (bf16 window, untrained)", Lctl), ("dense", Lde)):
            print(f"- {nm}: docs > 1.5x per arm: mean {np.mean((L > np.log(1.5)).sum(1)):.1f}, max {(L > np.log(1.5)).sum(1).max()}; > 1.2x mean {np.mean((L > np.log(1.2)).sum(1)):.1f}")
        # 2. recurrence: is the bad set a property of the documents?  split-half of independent arms (w316 vs w323)
        g1 = [k for k, a in enumerate(FTR_RQ) if a.startswith("w316/")]; g2 = [k for k, a in enumerate(FTR_RQ) if a.startswith("w323/")]
        rho = spearmanr(Lrq[g1].mean(0), Lrq[g2].mean(0))[0]
        pw = [spearmanr(Lrq[i], Lrq[j])[0] for i, j in itertools.combinations(range(len(FTR_RQ)), 2)]
        ps = [spearmanr(Lseed[i], Lseed[j])[0] for i, j in itertools.combinations(range(len(REFS_SEED)), 2)]
        print(f"- recurrence: Spearman of mean log r, w316 arms ({len(g1)}) vs w323 arms ({len(g2)}): {rho:.3f}; "
              f"pairwise rq-arm Spearman median {np.median(pw):.3f} [IQR {np.percentile(pw, 25):.3f}, {np.percentile(pw, 75):.3f}]; "
              f"seed-ref pairs {', '.join(f'{x:.3f}' for x in ps)}")
        # does the FTR log r track the seed noise (base luck)?  s_i = mean log(seed ref / base)
        s = Lseed.mean(0); f = Lrq.mean(0); c = Lctl.mean(0)
        print(f"- base luck: Spearman(mean FTR log r, mean seed-ref log r) = {spearmanr(f, s)[0]:.3f}; with ctl mean log r = {spearmanr(f, c)[0]:.3f}; "
              f"seed vs ctl = {spearmanr(s, c)[0]:.3f}")
        # re-referenced: FTR vs the seed-averaged reference (geo mean of base + 3 seed refs)
        ref = np.log(np.array([1.0] * n)) + np.concatenate([np.zeros((1, n)), Lseed]).mean(0)    # log(ref / base)
        Lrr = Lrq - ref
        b15r = (Lrr > np.log(1.5)).sum(0)
        print(f"- vs the seed-averaged reference (base + 3 re-encodes): docs > 1.5x per arm mean {np.mean((Lrr > np.log(1.5)).sum(1)):.1f} "
              f"(vs base {np.mean((Lrq > np.log(1.5)).sum(1)):.1f})")
        # 3. features
        feats = []
        for k, i in enumerate(ids):
            mm = m[str(i)]
            feats.append({"i": i, "xg": mm["xg_id"], "source": mm["source"], "category": mm["category"], "kind": mm["kind"], "lang": lang(mm),
                          "tokens": int(tok[k]), "rows": int(rows[k]), "base_kl_row": float(klr[k]),
                          "mean_logr_rq": float(f[k]), "med_logr_rq": float(np.median(Lrq[:, k])), "n_gt1.5_rq": int(b15[k]), "n_gt1.2_rq": int(b12[k]),
                          "mean_logr_dense": float(Lde.mean(0)[k]), "seed_logr": float(s[k]), "seed_max_logr": float(Lseed.max(0)[k]),
                          "ctl_logr": float(c[k]), "n_gt1.5_rq_vs_seedref": int(b15r[k])})
        out[p] = feats
        print(f"\n### by kind / category ({p}A): docs, mean log r rq (×100), share of all rq blow-up events (>1.5x), base KL/row\n")
        tot = b15.sum()
        for key in ("kind", "category"):
            grp = collections.defaultdict(list)
            for k, x in enumerate(feats): grp[x[key]].append(k)
            print(f"| {key} | docs | mean log r ×100 | blow-up events (share) | median base KL/row | median scored rows |\n|---|---|---|---|---|---|")
            for g, ks in sorted(grp.items(), key=lambda t: -b15[t[1]].sum()):
                print(f"| {g} | {len(ks)} | {100 * f[ks].mean():+.2f} | {b15[ks].sum()} ({100 * b15[ks].sum() / max(tot, 1):.0f} %) | {np.median(klr[ks]):.4f} | {int(np.median(rows[ks]))} |")
            print()
        # rows / base KL correlations
        print(f"- Spearman(mean FTR log r, log scored rows) = {spearmanr(f, np.log(rows))[0]:.3f}; with base KL/row = {spearmanr(f, klr)[0]:.3f}; "
              f"|log r| seed spread vs log rows = {spearmanr(np.abs(s), np.log(rows))[0]:.3f}")
        print(f"- Spearman(n_gt1.5_rq, log rows) = {spearmanr(b15, np.log(rows))[0]:.3f}\n")
        top = sorted(feats, key=lambda x: (-x["n_gt1.5_rq"], -x["mean_logr_rq"]))[:20]
        print(f"### recurring-bad documents {p}A (top 20 by # rq arms > 1.5x, of {len(FTR_RQ)})\n")
        print("| doc | source | kind | tokens | scored rows | base KL/row | # rq > 1.5x | # rq > 1.2x | median r rq | mean r dense | seed-ref r (mean / max) | ctl r | # > 1.5x vs seed-avg ref |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in top:
            print(f"| {x['xg']} | {x['source']} | {x['kind']} | {x['tokens']} | {x['rows']} | {x['base_kl_row']:.4f} | {x['n_gt1.5_rq']} | {x['n_gt1.2_rq']} | "
                  f"{np.exp(x['med_logr_rq']):.3f} | {np.exp(x['mean_logr_dense']):.3f} | {np.exp(x['seed_logr']):.3f} / {np.exp(x['seed_max_logr']):.3f} | {np.exp(x['ctl_logr']):.3f} | {x['n_gt1.5_rq_vs_seedref']} |")
        print()
    json.dump({"arms": {"rq": FTR_RQ, "dense": FTR_DENSE, "ctl": REFS_CTL, "seed": REFS_SEED}, "docs": out}, open("out/tail331.json", "w"), indent=0)


if __name__ == "__main__":
    main()
