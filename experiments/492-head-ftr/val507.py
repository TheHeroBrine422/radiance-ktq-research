#!/usr/bin/env python3
"""val507.py CACHEDIR OUT.json (box2, one card, ~1 min) -- does w507's state cache reproduce the KL reader?  The shipped 2.50 head (f16, as
headlab scores it) on the cached curve states of the first 8 documents, summed KL per document by ftr507's loss, against the reader's own
KL on the same documents during capture (reader-check.json).  Also the curve set's KL of the bf16 and the shipped head (step-0 references)."""
import json, sys
import numpy as np
import ftr507 as T
from data507 import load
D, OUT = sys.argv[1:3]; cv = load(f"cache:{D}:curve"); rc = json.load(open(f"{D}/reader-check.json"))
Ws = T.head("shipped").half(); ks = T.eval_set(Ws, cv); del Ws
kb = T.eval_set(T.bf16_head(), cv)
d = np.bincount(cv.doc, ks.astype(np.float64), cv.ndoc); e = np.bincount(cv.doc, kb.astype(np.float64), cv.ndoc); o = {"docs": []}
for k, r in enumerate(rc):
    assert cv.doc_ids[k] == f"{r['gold']}:{r['doc']}"; o["docs"].append(dict(doc=cv.doc_ids[k], reader=r["kl_sum"], cache_shipped=float(d[k]), cache_bf16=float(e[k])))
for h in ("shipped", "bf16"): o[f"sum_ratio_{h}"] = sum(x[f"cache_{h}"] for x in o["docs"]) / sum(x["reader"] for x in o["docs"])
o["curve_kl_shipped"], o["curve_kl_bf16"] = float(ks.mean()), float(kb.mean()); o["bf16_over_shipped"] = o["curve_kl_bf16"] / o["curve_kl_shipped"]
json.dump(o, open(OUT, "w"), indent=1); print(json.dumps(o, indent=1))
