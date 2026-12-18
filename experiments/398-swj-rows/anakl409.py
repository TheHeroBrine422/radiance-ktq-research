#!/usr/bin/env python3
"""anakl409.py OUT_PREFIX [--reads DIR] (w409; anakl396.py's pair / label / tail guard code, unchanged; box2) -- does swj fitted on radiance's own calibration rows
close the rad-convert gap? Paired KL reads (run343.py read, bf16 KV, gen-masked, shipped head + GDN a / b in every arm) on F2-CX A / F2-XC A of
NEW = the shipped 2.50 map through rad-convert + ktquant, psp=off, plugin seeds, #117, WITH swj_acts= (w409 rows) vs OFF (the same level without swj, w382a)
and vs the shipped 2.50 (base2.50); plus the references OFF vs shipped (the gap) and NEW vs w380-KTQswj (the tool path with swj, rxq rows).
Paired per-document HL with a 90 % document-bootstrap CI, ratio of means, tail guard. Writes OUT_PREFIX.md / .json. Half B is never read.
Pair (B / A): ratio < 1 = B better."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, "/data/q27/w367/code/experiments/367-qronos2")
import robust_paired as rp  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--reads", default="/data/q27/w343/reads"); a = ap.parse_args()
SETS = ("f2cxA", "f2xcA"); NAMES = {"NEW": "w409-swjrows", "NSWJ": "w409-nswj", "OFF": "w382a-pspoff", "base": "base2.50", "KTQSWJ": "w380-KTQswj"}


def load(name, s):
    r = json.load(open(f"{a.reads}/{name}/eval-{s}.json")); return {d["i"]: (d["kl_sum"], d["rows"]) for d in r["docs"] if d["rows"] > 0}


def pair(A, B):
    ks = sorted(set(A) & set(B)); assert len(ks) == len(A) == len(B), "different document sets"
    a_ = np.array([A[k][0] for k in ks]); b_ = np.array([B[k][0] for k in ks]); n_ = np.array([A[k][1] for k in ks], float)
    d = rp.decide(a_, b_, n_)
    med = float(np.median(a_ / n_)); ratio = b_ / a_; absinc = (b_ - a_) / n_
    hit = [{"doc": int(ks[j]), "ratio": float(ratio[j]), "abs_kl_per_row_increase": float(absinc[j])} for j in range(len(ks)) if ratio[j] >= 1.5 and absinc[j] > 0.5 * med]
    return {"docs": len(ks), "hl": d["hl_ratio"], "ci90": d["hl_ci"], "rom": d["ratio_of_means"], "better": d["docs_better"], "worse": d["docs_worse"],
            "kl_A": float(a_.sum() / n_.sum()), "kl_B": float(b_.sum() / n_.sum()), "abs_change": float(b_.sum() / n_.sum() - a_.sum() / n_.sum()),
            "guard_fired": bool(d["guard_fired"] and hit), "guard_docs": hit}


def label(x, y):
    if x["ci90"][0] > 1 or y["ci90"][0] > 1: return "negative"
    if x["ci90"][1] < 1 and y["ci90"][1] < 1: return "pass-but-guard" if (x["guard_fired"] or y["guard_fired"]) else "pass"
    if x["hl"] < 1 and y["hl"] < 1 and (x["ci90"][1] < 1 or y["ci90"][1] < 1): return "positive but unconfirmed"
    if abs(x["hl"] - 1) < 0.005 and abs(y["hl"] - 1) < 0.005: return "null"
    return "inconclusive"


R = {}; L = ["| pair (B / A) | set | docs | HL [90 % CI] | ratio of means | better / worse | KL A -> B (abs change) | guard |", "|---|---|---|---|---|---|---|---|"]
PAIRS = {"NEW_vs_OFF (swj on radiance rows, same recipe)": ("NEW", "OFF"), "NEW_vs_shipped2.50": ("NEW", "base"), "OFF_vs_shipped2.50 (the gap, reference)": ("OFF", "base"),
         "NEW_vs_KTQswj (tool path + swj on rxq rows, reference)": ("NEW", "KTQSWJ"),
         "NEW_vs_NSWJ (swj effect: same plugin / recipe, gate_up re-encoded without swj)": ("NEW", "NSWJ"), "NSWJ_vs_OFF (control: re-encode of the gate_up, no swj)": ("NSWJ", "OFF"),
         "NSWJ_vs_shipped2.50": ("NSWJ", "base")}
for tag, (nb, na) in PAIRS.items():
    R[tag] = {}
    for s in SETS:
        r = pair(load(NAMES[na], s), load(NAMES[nb], s)); R[tag][s] = r
        L.append(f"| {tag} | {s} | {r['docs']} | {r['hl']:.4f} [{r['ci90'][0]:.4f}, {r['ci90'][1]:.4f}] | {r['rom']:.4f} | {r['better']} / {r['worse']} | {r['kl_A']:.5f} -> {r['kl_B']:.5f} ({r['abs_change']:+.5f}) | "
                 + ("FIRED " + str([(g['doc'], round(g['ratio'], 2), round(g['abs_kl_per_row_increase'], 4)) for g in r["guard_docs"]]) if r["guard_fired"] else "no") + " |")
for t in list(R): R["label " + t] = label(R[t]["f2cxA"], R[t]["f2xcA"])
L.append("\n" + "; ".join(f"**{t}: {R['label ' + t]}**" for t in list(R) if not t.startswith("label")) + ". Expectation (lead): NEW / OFF ~ 0.92-0.94, NEW / shipped ~ 1; control: NSWJ / OFF ~ 1. Labels are anakl's rule (negative = CI above 1 on either set).")
open(a.out + ".md", "w").write("\n".join(L) + "\n"); json.dump(R, open(a.out + ".json", "w"), indent=1); print("\n".join(L))
