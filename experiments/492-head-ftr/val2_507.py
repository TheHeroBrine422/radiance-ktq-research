#!/usr/bin/env python3
"""val2_507.py CACHEDIR OUT.json (box2, one card, ~1 min) -- the 0.4 % between the cache and the KL reader (val507: cached states + float shipped
head = 0.9956 of the reader's KL on its 8 check documents).  Hypothesis: the reader runs the KTQ head on int8 activations (a8: inputs x suh,
Hadamard-128 rotated, int8 per (row, 128 inputs), mapped back; headlab.a8 = the int8 path's input), the cache read used float inputs.  Same
loss as the reader (golden top-512 + tail, old mask), per document, both ways."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/hero/q27/w476/code"); import headlab as L
import ftr507 as T
from data507 import load
D, OUT = sys.argv[1:3]; rc = json.load(open(f"{D}/reader-check.json")); cv = load(f"cache:{D}:curve@old"); cv.T = None
Q, su, sv, _ = L.load_level(f"{L.LV['250']}/head", f"{L.LV['250']}/R16.npy"); W = Q.mul_(su).mul_(sv[:, None]).half(); del Q; h = L.had128().float()
o = {"docs": []}
for k, r in enumerate(rc):
    ix = np.nonzero(cv.doc == k)[0]; x, tid, tlp, pt, _ = cv.batch(ix, T.dev); s = {}
    for nm, xx in (("float", x), ("a8", torch.cat([L.a8(x[i:i + 1024], su, h) for i in range(0, len(x), 1024)]))):
        s[nm] = float(sum(T.kl_grad_top(xx[i:i + 1024].half(), W, tid[i:i + 1024], tlp[i:i + 1024], pt[i:i + 1024], False)[0].double().sum() for i in range(0, len(x), 1024)))
    o["docs"].append(dict(doc=cv.doc_ids[k], reader=r["kl_sum"], **{f"cache_{n}": v for n, v in s.items()}, **{f"ratio_{n}": v / r["kl_sum"] for n, v in s.items()}))
    print(o["docs"][-1], flush=True)
for n in ("float", "a8"): o[f"sum_ratio_{n}"] = sum(d[f"cache_{n}"] for d in o["docs"]) / sum(d["reader"] for d in o["docs"])
json.dump(o, open(OUT, "w"), indent=1); print({k: v for k, v in o.items() if k != "docs"})
