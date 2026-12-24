#!/usr/bin/env python3
"""val507.py CACHEDIR OUT.json (box2, one card, ~2 min) -- does w507's state cache reproduce the KL reader?  (1) The shipped 2.50 head on the
cached curve states of the first 8 documents, summed KL per document by the golden's top-512 loss (the reader's form, old mask), against the
reader's own KL during capture (reader-check.json).  (2) Curve-set KL of the bf16 and the shipped head, exact (teacher states, model mask) and
top-512; their ratio is the lumping (+ teacher) offset, ~0.989 on w476's judge slice."""
import json, sys
import numpy as np
import ftr507 as T
from data507 import load
D, OUT = sys.argv[1:3]; rc = json.load(open(f"{D}/reader-check.json")); o = {"docs": []}
T.WT = T.bf16_head(); Ws = T.head("shipped").half()
old = load(f"cache:{D}:curve@old"); old.T = None; ks, kb = T.eval_heads([Ws, T.WT], old)
d = np.bincount(old.doc, ks.astype(np.float64), old.ndoc); e = np.bincount(old.doc, kb.astype(np.float64), old.ndoc)
for k, r in enumerate(rc):
    assert old.doc_ids[k] == f"{r['gold']}:{r['doc']}"; o["docs"].append(dict(doc=old.doc_ids[k], reader=r["kl_sum"], cache_shipped=float(d[k]), cache_bf16=float(e[k])))
for h in ("shipped", "bf16"): o[f"sum_ratio_{h}"] = sum(x[f"cache_{h}"] for x in o["docs"]) / sum(x["reader"] for x in o["docs"])
cv = load(f"cache:{D}:curve"); o["has_teacher"] = cv.T is not None
if cv.T is not None:
    xs, xb = T.eval_heads([Ws, T.WT], cv); T_ = cv.T; cv.T = None; ts, tb = T.eval_heads([Ws, T.WT], cv); cv.T = T_
    o.update(curve_exact_shipped=float(xs.mean()), curve_exact_bf16=float(xb.mean()), curve_top512_shipped=float(ts.mean()), curve_top512_bf16=float(tb.mean()),
             top512_over_exact_bf16=float(tb.mean() / xb.mean()), bf16_over_shipped_exact=float(xb.mean() / xs.mean()), rows=len(cv))
    ty = np.array(cv.kinds)[cv.doc]; o["exact_bf16_by_kind"] = {k: float(xb[ty == k].mean()) for k in sorted(set(cv.kinds))}
json.dump(o, open(OUT, "w"), indent=1); print(json.dumps(o, indent=1))
