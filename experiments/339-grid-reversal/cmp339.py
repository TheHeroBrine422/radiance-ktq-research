#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""cmp339.py REF:ARM [REF:ARM ..] [--sets cxA,xcA,f2cxA,f2xcA] [--json OUT] (w339) -- paired per-document comparison of two reads per set (robust_paired: HL ratio ARM / REF with a
90 % document-bootstrap CI, ratio of means, tail guard), plus the w331 tail docs (cx-0033 / 37 / 46 / 49, F-CX A) and per set the > 1.5x / > 2x counts.
A read name resolves per set to the first existing eval-<set>.json among: /data/q27/w339/reads/NAME, /data/q27/w326/pass1/reads/NAME, /data/q27/w338/reads/NAME (F2 sets),
/data/q27/w323/reads/NAME (cx / xc); 'base' = the shipped 2.50 (w323 base2.50 for cx / xc, w338 base2.50 for F2, w335 s0-base2.50 for lcA). Half-A sets only."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue"); import robust_paired as rp

ap = argparse.ArgumentParser(); ap.add_argument("pairs", nargs="+"); ap.add_argument("--sets", default="cxA,xcA,f2cxA,f2xcA,lcA"); ap.add_argument("--json", default=None)
a = ap.parse_args()
Q = "/data/q27"; TAIL = [33, 37, 46, 49]


def path(name, s):
    if name == "base": name = "base2.50" if s != "lcA" else "s0-base2.50"
    for d in (f"{Q}/w339/reads", f"{Q}/w326/pass1/reads", f"{Q}/w338/reads", f"{Q}/w323/reads", f"{Q}/w335/reads"):
        p = f"{d}/{name}/eval-{s}.json"
        if os.path.exists(p): return p
    return None


def docs(p): return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0}


out = []
for pr in a.pairs:
    ref, arm = pr.split(":")
    for s in a.sets.split(","):
        pa, pb = path(ref, s), path(arm, s)
        if not pa or not pb: continue
        A_, B_ = docs(pa), docs(pb); ks = sorted(set(A_) & set(B_))
        A = np.array([A_[k][0] for k in ks]); B = np.array([B_[k][0] for k in ks]); N = np.array([A_[k][1] for k in ks]); r = B / A
        c = rp.compare(A, B, N); fired, g = rp.tail_guard(A, B)
        rec = {"ref": ref, "arm": arm, "set": s, "docs": len(ks), "hl": round(c["ratio"], 4), "ci": [round(x, 4) for x in c["ci"]], "rom": round(c["ratio_of_means"], 4),
               "gt1.5": int((r > 1.5).sum()), "gt2": int((r > 2).sum()), "better": int((B < A).sum()), "guard": bool(fired), "kl_ref": round(float(A.sum() / N.sum()), 6),
               "kl_arm": round(float(B.sum() / N.sum()), 6), "worst3": [[int(ks[i]), round(float(r[i]), 2)] for i in np.argsort(-r)[:3]]}
        if s == "cxA":
            t = {i: B_[i][0] / A_[i][0] for i in TAIL if i in A_ and i in B_}
            rec["tail"] = {f"cx-{i:04d}": round(v, 3) for i, v in t.items()}; rec["tail_gm"] = round(float(np.exp(np.mean(np.log(list(t.values()))))), 3)
        out.append(rec)
        print(f"{ref:>14} -> {arm:<16} {s:6} HL {rec['hl']:.4f} [{rec['ci'][0]:.4f}, {rec['ci'][1]:.4f}] rom {rec['rom']:.4f} >1.5x {rec['gt1.5']:2d} >2x {rec['gt2']:2d} "
              f"better {rec['better']}/{rec['docs']}" + (f" tail-gm {rec['tail_gm']}" if "tail_gm" in rec else "") + f" worst {rec['worst3']}", flush=True)
if a.json: json.dump(out, open(a.json, "w"), indent=1)
