#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyze316.py READS_DIR OUT.md [--probes probes.tsv[,probes2.tsv]] [--json OUT.json] (w316) -- the pre-registered reads (PREREG.md section 3) of the FTR family screen.
READS_DIR holds `<TAG>-<MODE>/eval-<cxA|xcA>.json` (ev316.py; MODE base / dense / rq; TAG `base` for the shipped 2.50) and, optionally, `<TAG>-rq-result.json` (requant316's result.json).
Per arm and pool: HL ratio rq / base (90 % document bootstrap CI), ratio of means, documents > 1.5x / > 2x worse, tail guard, HL(rq / dense), HL(dense / base), label (PREREG), then
the family ranking and the rank correlation with the probe prices (w309 probes.tsv m_dkl, gate + up summed)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust_paired as rp
import fam316

POOLS = ("cxA", "xcA")


def load(d, tag, mode, pool):
    p = f"{d}/{tag}-{mode}/eval-{pool}.json"
    if not os.path.exists(p): return None
    r = json.load(open(p)); docs = r["docs"]
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in docs if x["rows"] > 0}


def paired(a, b):
    """a, b = {doc: (kl_sum, rows)}; HL(b / a) + guard on the common documents"""
    ks = sorted(set(a) & set(b)); A = np.array([a[k][0] for k in ks]); B = np.array([b[k][0] for k in ks]); N = np.array([a[k][1] for k in ks])
    c = rp.compare(A, B, N); fired, g = rp.tail_guard(A, B); r = B / A
    return {"docs": len(ks), "hl": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "gt1.5": int((r > 1.5).sum()), "gt2": int((r > 2).sum()),
            "better": int((B < A).sum()), "worse": int((B > A).sum()), "guard_fired": fired, "excess_mass": g["excess_mass"], "kl_a": float(A.sum() / N.sum()), "kl_b": float(B.sum() / N.sum())}


def label(x, y):
    """PREREG section 3 on the (F-CX A, F-XC A) pairs of rq / base"""
    if x is None: return "no read"
    if y is None: return "one pool only (F-CX A): " + ("positive, CI upper < 1" if x["ci"][1] < 1 else "inconclusive" if x["ci"][0] <= 1 else "negative")
    if x["ci"][0] > 1 or y["ci"][0] > 1: return "negative"
    if x["ci"][1] < 1 and y["ci"][1] < 1: return "pass-but-guard" if (x["guard_fired"] or y["guard_fired"]) else "pass"
    if x["hl"] < 1 and y["hl"] < 1 and (x["ci"][1] < 1 or y["ci"][1] < 1): return "positive but unconfirmed"
    if abs(x["hl"] - 1) < 0.005 and abs(y["hl"] - 1) < 0.005: return "null"
    return "inconclusive"


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y); return float(r.statistic), float(r.pvalue)


def main():
    d, out = sys.argv[1], sys.argv[2]
    probes = sys.argv[sys.argv.index("--probes") + 1].split(",") if "--probes" in sys.argv else []
    jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    res = {}; lines = []
    base = {p: load(d, "base", "base", p) for p in POOLS}
    lines.append("# w316 FTR family screen: reads (half A of F-CX / F-XC; B never read)\n")
    lines.append("HL = Hodges-Lehmann ratio of per-document KL ratios (B / A, < 1 = B better), 90 % document-bootstrap CI; A = the shipped 2.50, B = the arm. RoM = ratio of means. "
                 "gt1.5 / gt2 = documents more than 1.5x / 2x worse than shipped. Guard = #274 tail guard.\n")
    hdr = "| arm | tensors | K | pool | docs | HL rq / base [90 % CI] | RoM | gt1.5 / gt2 | guard | HL dense / base | HL rq / dense |"
    lines.append(hdr); lines.append("|" + "---|" * (hdr.count("|") - 1))
    for tag in fam316.ARMS:
        arm = fam316.arm(tag); r = {"rq": {}, "dense": {}, "rq_vs_dense": {}}
        rr = f"{d}/{tag}-rq-result.json"
        if os.path.exists(rr):
            pk = json.load(open(rr))["per_key"]; r["requant"] = pk; r["K"] = json.load(open(rr)).get("K")
        for p in POOLS:
            if base[p] is None: continue
            rq, dn = load(d, tag, "rq", p), load(d, tag, "dense", p)
            if rq: r["rq"][p] = paired(base[p], rq)
            if dn: r["dense"][p] = paired(base[p], dn)
            if rq and dn: r["rq_vs_dense"][p] = paired(dn, rq)
        r["label"] = label(r["rq"].get("cxA"), r["rq"].get("xcA"))
        if not r["rq"] and not r["dense"]: continue                      # an arm nothing was read for yet
        res[tag] = r
        for p in POOLS:
            x = r["rq"].get(p)
            if not x: continue
            dd, rd = r["dense"].get(p), r["rq_vs_dense"].get(p)
            fm = lambda z: f"{z['hl']:.4f}" if z else "-"
            lines.append(f"| {tag} | {','.join(k.split('layers.')[1] for k in arm['keys'])} | {r.get('K', '')} | {p} | {x['docs']} | **{x['hl']:.4f}** [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}] | {x['rom']:.4f} | "
                         f"{x['gt1.5']} / {x['gt2']} | {'FIRED' if x['guard_fired'] else 'ok'} | {fm(dd)} | {fm(rd)} |")
        lines.append(f"| {tag} | | | **label** | | **{r['label']}** | | | | | |")
    lines.append("\n## Ranking by the F-CX A HL ratio (rq / base; lower = bigger gain)\n")
    rk = sorted((t for t in res if "cxA" in res[t]["rq"]), key=lambda t: res[t]["rq"]["cxA"]["hl"])
    lines.append("| rank | arm | F-CX A HL | F-XC A HL | label |"); lines.append("|---|---|---|---|---|")
    for i, t in enumerate(rk):
        x, y = res[t]["rq"]["cxA"], res[t]["rq"].get("xcA")
        lines.append(f"| {i + 1} | {t} | {x['hl']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}] | {'%.4f' % y['hl'] if y else '-'} | {res[t]['label']} |")
    both = [t for t in rk if "xcA" in res[t]["rq"]]
    if len(both) >= 4:
        rho, p = spearman([res[t]["rq"]["cxA"]["hl"] for t in both], [res[t]["rq"]["xcA"]["hl"] for t in both]); res["_rank_cx_vs_xc"] = {"spearman": rho, "p": p, "n": len(both)}
        lines.append(f"\nF-CX A vs F-XC A ranking over {len(both)} arms: Spearman {rho:.2f} (p {p:.3f}).")
    if probes:
        for pf in probes:
            if not os.path.exists(pf): continue
            hdr_ = open(pf).readline().rstrip("\n").split("\t"); ix = hdr_.index("m_dkl")
            P = {l.split("\t")[0]: float(l.rstrip("\n").split("\t")[ix]) for l in list(open(pf))[1:]}
            xs, ys, names = [], [], []
            for t in rk:
                arm = fam316.arm(t)
                if all(k in P for k in arm["keys"]): xs.append(sum(P[k] for k in arm["keys"])); ys.append(1 - res[t]["rq"]["cxA"]["hl"]); names.append(t)
            if len(xs) >= 4:
                rho, p = spearman(xs, ys); res.setdefault("_probe_corr", {})[os.path.basename(pf)] = {"spearman": rho, "p": p, "n": len(xs)}
                lines.append(f"\nGain (1 - HL, F-CX A) vs probe price m_dkl (K2.5 -> K2.0 swap) of {os.path.basename(pf)}: Spearman {rho:.2f} (p {p:.3f}), {len(xs)} arms (exploratory).")
    open(out, "w").write("\n".join(lines) + "\n")
    if jout: json.dump(res, open(jout, "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
