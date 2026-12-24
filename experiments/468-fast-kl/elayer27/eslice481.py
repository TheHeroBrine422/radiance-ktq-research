#!/usr/bin/env python3
"""eslice481.py OUT.jsonl (box2, CPU): documents for the 27B's layer-local error (PREREG.md): whole documents of w309's xgap Hessian set, <= 4,096 tokens, not (near-)copies of calib or of a judge slice; ~40k tokens spread over the source groups."""
import collections, json, sys
import numpy as np
D = "/data/q27/w309/meta/xgap309"; m = json.load(open(f"{D}/kld.json"))["docs"]; t = np.fromfile(f"{D}/tokens.i32", np.int32); off = np.concatenate([[0], np.cumsum([d["tokens"] for d in m])])
def H(x):
    p, h = np.uint64(1099511628211), np.zeros(max(len(x) - 7, 0), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(8 if len(h) else 0): h = h * p + (x[j:len(x) - 7 + j].astype(np.uint64) + np.uint64(1469598103))
    return h
ref = np.unique(np.concatenate([H(np.fromfile(p, np.int32)) for p in ("/data/q27/challenge/golden/calib/tokens.i32", "/hero/q27/w480/data/J/tokens.i32", "/hero/q27/w464/gold27/t27/golden/tokens.i32")])); print("reference shingles", len(ref))
grp = {"wildchat": "chat", "oasst2": "chat", "aya_dataset": "chat", "the-stack-smol-xl": "code", "stackv2-edu": "code", "wikipedia": "encyclopedic", "fineweb2-hq": "web", "fineweb-2": "web", "hermes-fc": "tools", "glaive-fc-v2": "tools", "when2call": "tools"}
want = {"chat": 10000, "code": 10000, "web": 8000, "encyclopedic": 6000, "tools": 6000}; got, S, drop = collections.Counter(), [], collections.Counter(); rng = np.random.default_rng(481)
for i in rng.permutation(len(m)):
    g = grp.get(m[i]["source"].split("/")[0]); n = m[i]["tokens"]
    if g is None or got[g] >= want[g] or not 200 <= n <= 4096 or got[g] + n > want[g] * 1.25: continue
    x = t[off[i]:off[i + 1]]; h = H(x); k = np.minimum(np.searchsorted(ref, h), len(ref) - 1); f = float((ref[k] == h).mean())
    if f > .3: drop[g] += 1; continue
    got[g] += n; S.append({"tokens": x.tolist(), "doc": f"xg-fin:{m[i]['orig']}", "category": g, "source": m[i]["source"], "seen": round(f, 3)})
open(sys.argv[1], "w").writelines(json.dumps(d) + "\n" for d in S); c = collections.Counter(d["category"] for d in S); print(len(S), "documents", sum(got.values()), "tokens", {g: (c[g], got[g]) for g in want}, "left out as near-copies", dict(drop), "largest share seen", max(d["seen"] for d in S))
