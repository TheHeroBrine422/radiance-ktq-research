#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""null345.py OUT.json (w345 X1, box2 CPU; the dad1 radiance per-doc files copied to /data/q27/w345/rad-dad1/) -- per-document null band: the same level read twice
by paths that should agree up to rounding (python Q1k vs Q16k for shipped and ctl8k; radiance TP1 (dad1, stock 2.5.0 + plugin) vs python Q1k for shipped). Per doc
d = log(read1 / read2); null SD per doc = sqrt(mean over the pairs of d^2 / 2). Reports per pool the median null SD over chat / plain docs and the SD of d per pair.
Critic rule: median chat null SD >= 0.15 -> LC-based calls with |delta log| < 2 SD are re-labelled inconclusive (sp8 vs sp4, rank-16, psp's guard)."""
import json, os, sys
import numpy as np
R3 = "/data/q27/w343/reads"; R5 = "/data/q27/w345/reads"; RD = "/data/q27/w345/rad-dad1"
CORP = {"f2cxA": "/data/q27/pools338/cx/corpus.jsonl", "f2xcA": "/data/q27/pools338/xc/corpus.jsonl", "lcA": "/data/q27/pools335/lc/corpus.jsonl"}
PAIRS = [("shipped py1k vs py16k", f"{R3}/base2.50", f"{R5}/base-q16k"), ("ctl8k py1k vs py16k", f"{R3}/ctl8k", f"{R5}/ctl8k-q16k"),
         ("shipped rad-TP1 vs py1k", f"{RD}/base", f"{R3}/base2.50")]


def rd(d, s):
    p = f"{d}/eval-{s}.json"
    return {x["i"]: x["kl_sum"] for x in json.load(open(p))["docs"] if x["rows"] > 0} if os.path.exists(p) else None


out = {}
for s, corp in CORP.items():
    kind = [json.loads(l)["kind"] for l in open(corp)]
    D = {}; per = {}
    for name, a, b in PAIRS:
        A, B = rd(a, s), rd(b, s)
        if A is None or B is None: per[name] = "pending"; continue
        ks = sorted(set(A) & set(B)); d = np.log(np.array([A[k] / B[k] for k in ks]))
        per[name] = {"docs": len(ks), "sd": round(float(d.std()), 4), "median_abs": round(float(np.median(np.abs(d))), 4), "max_abs": round(float(np.abs(d).max()), 4)}
        for k, v in zip(ks, d): D.setdefault(k, []).append(v)
    sd = {k: float(np.sqrt(np.mean(np.square(v)) / 2)) for k, v in D.items()}
    ch = [v for k, v in sd.items() if kind[k] == "chat"]; pl = [v for k, v in sd.items() if kind[k] != "chat"]
    out[s] = {"pairs": per, "median_null_sd_chat": round(float(np.median(ch)), 4) if ch else None, "median_null_sd_plain": round(float(np.median(pl)), 4) if pl else None,
              "p90_null_sd_chat": round(float(np.percentile(ch, 90)), 4) if ch else None, "per_doc_null_sd": {str(k): round(v, 4) for k, v in sorted(sd.items())}}
    print(s, json.dumps({k: v for k, v in out[s].items() if k != "per_doc_null_sd"}))
json.dump(out, open(sys.argv[1], "w"), indent=1)
