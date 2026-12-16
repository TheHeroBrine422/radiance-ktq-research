#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana380.py OUT_PREFIX [--reads DIR] (w380; adapted from w367 anaF367.py) -- the paired reads of the full-depth arms (KTQ = ktquant-encoded 2.50 trunk at seed offset 1 with our sign draws, QC = w367's plain re-encode, same seed offset / allocation / swj) on F2-CX A (decides), F2-XC A (confirms), LC-A (tail report), from `run343.py read` outputs
DIR/<name>/eval-<set>.json ({docs: [{i, rows, kl_sum}]}): QF+swj vs QC+swj (THE decision), and, as reports, QF+swj vs the shipped 2.50 and QC+swj vs the shipped 2.50 (DIR/base2.50, same code path).
Per pair and set: paired per-document Hodges-Lehmann ratio B / A with a 90 % document-bootstrap CI (robust_paired, 2000 reps), ratio of means, better / worse counts, absolute KL of A and B (sum kl_sum / sum rows) and the change,
the tail guard (robust_paired.tail_guard fired AND >= 1 document with ratio >= 1.5 and an absolute KL-per-row increase > 0.5 x the pool's median document KL; user 12-10) with the documents listed; the label of RULES section 4 on the
QF / QC pair (pass / positive but unconfirmed / null / negative / inconclusive) from F2-CX A and F2-XC A. Writes OUT_PREFIX.md and OUT_PREFIX.json. Half B is never read (the eval jsons are the A halves)."""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, "/data/q27/w367/code/experiments/367-qronos2")
import robust_paired as rp  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--reads", default="/data/q27/w343/reads"); a = ap.parse_args()
SETS = ("f2cxA", "f2xcA", "lcA"); NAMES = {"KTQ": "w380-KTQswj", "QC": "w367-QCswj", "base": "base2.50"}


def load(name, s):
    r = json.load(open(f"{a.reads}/{name}/eval-{s}.json")); return {d["i"]: (d["kl_sum"], d["rows"]) for d in r["docs"] if d["rows"] > 0}


def pair(A, B):
    ks = sorted(set(A) & set(B)); assert len(ks) == len(A) == len(B), "different document sets"
    a_ = np.array([A[k][0] for k in ks]); b_ = np.array([B[k][0] for k in ks]); n_ = np.array([A[k][1] for k in ks], float)
    d = rp.decide(a_, b_, n_); c = rp.compare(a_, b_, n_, "hl", 0.90, 2000, 0)
    med = float(np.median(a_ / n_)); ratio = b_ / a_; absinc = (b_ - a_) / n_
    hit = [{"doc": int(ks[j]), "ratio": float(ratio[j]), "abs_kl_per_row_increase": float(absinc[j]), "kl_per_row_A": float(a_[j] / n_[j])} for j in range(len(ks)) if ratio[j] >= 1.5 and absinc[j] > 0.5 * med]
    guard = bool(d["guard_fired"] and hit)
    return {"docs": len(ks), "hl": d["hl_ratio"], "ci90": d["hl_ci"], "rom": d["ratio_of_means"], "better": d["docs_better"], "worse": d["docs_worse"], "kl_A": float(a_.sum() / n_.sum()), "kl_B": float(b_.sum() / n_.sum()),
            "abs_change": float(b_.sum() / n_.sum() - a_.sum() / n_.sum()), "median_doc_kl_A": med, "guard_fired": guard, "guard_rp": d["guard"], "guard_docs": hit, "estimands_disagree": d["estimands_disagree"]}


def label(x, y):
    if x["ci90"][0] > 1 or y["ci90"][0] > 1: return "negative"
    if x["ci90"][1] < 1 and y["ci90"][1] < 1: return "pass-but-guard" if (x["guard_fired"] or y["guard_fired"]) else "pass"
    if x["hl"] < 1 and y["hl"] < 1 and (x["ci90"][1] < 1 or y["ci90"][1] < 1): return "positive but unconfirmed"
    if abs(x["hl"] - 1) < 0.005 and abs(y["hl"] - 1) < 0.005: return "null"
    return "inconclusive"


R = {}; L = ["| pair (B / A) | set | docs | HL [90 % CI] | ratio of means | better / worse | KL A -> B (abs change) | guard |", "|---|---|---|---|---|---|---|---|"]
for tag, (nb, na) in {"KTQ_vs_QC (equivalence)": ("KTQ", "QC"), "KTQ_vs_shipped2.50": ("KTQ", "base"), "QC_vs_shipped2.50 (seed-spread reference)": ("QC", "base")}.items():
    R[tag] = {}
    for s in SETS:
        r = pair(load(NAMES[na], s), load(NAMES[nb], s)); R[tag][s] = r
        L.append(f"| {tag} | {s} | {r['docs']} | {r['hl']:.4f} [{r['ci90'][0]:.4f}, {r['ci90'][1]:.4f}] | {r['rom']:.4f} | {r['better']} / {r['worse']} | {r['kl_A']:.5f} -> {r['kl_B']:.5f} ({r['abs_change']:+.5f}) | "
                 + ("FIRED " + str([(g['doc'], round(g['ratio'], 2), round(g['abs_kl_per_row_increase'], 4)) for g in r["guard_docs"]]) if r["guard_fired"] else "no") + " |")
R["label_KTQ_vs_QC"] = label(R["KTQ_vs_QC (equivalence)"]["f2cxA"], R["KTQ_vs_QC (equivalence)"]["f2xcA"])
L.append(f"\n**Label (RULES section 4 wording, KTQ+swj / QC+swj on F2-CX A + F2-XC A; here an equivalence read, not a method decision): {R['label_KTQ_vs_QC']}**; LC-A is the tail report (whole-panel KL above; the per-assistant-turn slope is not in the eval json). One seed, one allocation: gaps inside ~1.5 % are noise-level.")
open(a.out + ".md", "w").write("\n".join(L) + "\n"); json.dump(R, open(a.out + ".json", "w"), indent=1); print("\n".join(L))
