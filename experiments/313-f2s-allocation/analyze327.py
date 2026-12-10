#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""analyze327.py READS_DIR OUT.json (w327, #313) -- paired per-document reads of the f2s arms vs the shipped 2.50 (`base2.50`) and vs its same-code re-encode
(`mix2.50-on-s0`, w323 item 1), on F-CX A (decide) and F-XC A (confirm); F-OOD A report-only (base2.50 only has it). READS_DIR/<name>/eval-<pool>.json (ev323.py).
Statistic: robust_paired (w323 / #274): HL ratio arm / control with a 90 % document-bootstrap CI, ratio of means, tail guard; label as w323's PREREG section 3."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robust_paired as rp

ARMS = ("w327-F-nonorm", "w327-F-norm"); CTL = ("base2.50", "mix2.50-on-s0"); POOLS = ("cxA", "xcA", "oodA")


def load(d, name, pool):
    p = f"{d}/{name}/eval-{pool}.json"
    if not os.path.exists(p): return None
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0}


def paired(a, b):
    ks = sorted(set(a) & set(b)); A = np.array([a[k][0] for k in ks]); B = np.array([b[k][0] for k in ks]); N = np.array([a[k][1] for k in ks])
    c = rp.compare(A, B, N); fired, g = rp.tail_guard(A, B); r = B / A
    return {"docs": len(ks), "hl": c["ratio"], "ci": c["ci"], "rom": c["ratio_of_means"], "gt1.5": int((r > 1.5).sum()), "gt2": int((r > 2).sum()),
            "better": int((B < A).sum()), "worse": int((B > A).sum()), "guard_fired": fired, "kl_a": float(A.sum() / N.sum()), "kl_b": float(B.sum() / N.sum())}


def label(x, y):
    if x is None: return "no read"
    if y is None: return "one pool only"
    if x["ci"][0] > 1 or y["ci"][0] > 1: return "negative"
    if x["ci"][1] < 1 and y["ci"][1] < 1: return "pass-but-guard" if (x["guard_fired"] or y["guard_fired"]) else "pass"
    if x["hl"] < 1 and y["hl"] < 1 and (x["ci"][1] < 1 or y["ci"][1] < 1): return "positive but unconfirmed"
    if abs(x["hl"] - 1) < 0.005 and abs(y["hl"] - 1) < 0.005: return "null"
    return "inconclusive"


d, out = sys.argv[1], sys.argv[2]
R = {}
for arm in ARMS:
    for ctl in CTL:
        r = {p: (paired(load(d, ctl, p), load(d, arm, p)) if load(d, ctl, p) and load(d, arm, p) else None) for p in POOLS}
        r["label"] = label(r["cxA"], r["xcA"]); R[f"{arm} / {ctl}"] = r
        for p in POOLS:
            x = r[p]
            if x: print(f"{arm:15s} / {ctl:14s} {p:5s} docs {x['docs']:4d} HL {x['hl']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}] RoM {x['rom']:.4f} "
                        f"KL {x['kl_a']:.5f} -> {x['kl_b']:.5f} better/worse {x['better']}/{x['worse']} gt1.5 {x['gt1.5']} guard {x['guard_fired']}")
        print(f"   label: {r['label']}")
json.dump(R, open(out, "w"), indent=1)
