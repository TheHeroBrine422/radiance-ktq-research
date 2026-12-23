#!/usr/bin/env python3
"""kl485.py GOLD RESDIR OUT.json [--tok DIR] -- the 27B's KL reads (run485.sh) compared by typical.py: main / I / S / A against base, and I against S (same values, IQ8R record against bf16 splice).
Masks: `model` = every assistant-written token (gen.u8 minus what the template writes, packs.py; built here, GOLD is not touched), `official` = gen.u8.  Dense model: floor 0, top-1 against 100 %."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from typical import stat, top1, tails
from packs import generation_prefixes, template_written
from transformers import AutoTokenizer
G, R, out = sys.argv[1:4]; tok = sys.argv[5] if len(sys.argv) > 5 else "/data/q27/models/qwen38-27b-bf16"
k = json.load(open(f"{G}/kld.json")); T = np.fromfile(f"{G}/tokens.i32", np.int32); off = np.fromfile(f"{G}/gen.u8", np.uint8) > 0; mod = off.copy(); doc = np.full(k["rows"], -1); at = 0
on, of = generation_prefixes(AutoTokenizer.from_pretrained(tok))
for i, d in enumerate(k["docs"]):
    ids = T[at:at + d["tokens"]]; at += d["tokens"]; j = np.arange(d["score_from"], d["tokens"] - 1); r = d["row0"] + j - d["score_from"]; doc[r] = i
    if (ids == on[0]).any(): mod[r[np.asarray(template_written(ids.tolist(), on, of))[j + 1] & off[r]]] = False
assert at == len(T) and (doc >= 0).all()
X = {a: np.fromfile(f"{R}/kl-{a}.json.rows", np.float32).reshape(-1, 4) for a in ("base", "main", "I", "S", "A")}; assert all(len(x) == k["rows"] for x in X.values())
print("rows", k["rows"], "docs", len(k["docs"]), "scored official", int(off.sum()), "model", int(mod.sum()))
print("base vs main bit-identical rows:", X["base"].tobytes() == X["main"].tobytes()); res = {"identical_base_main": X["base"].tobytes() == X["main"].tobytes()}
for mn, m in (("model", mod), ("official", off)):
    dm = doc[m]; n = np.bincount(dm, minlength=len(k["docs"])).astype(float); S = {a: np.bincount(dm, x[m, 0].astype(float), len(n)) for a, x in X.items()}; t = {a: np.bincount(dm, x[m, 3].astype(float), len(n)) for a, x in X.items()}; u = n > 0
    print(f"== mask {mn}: {int(u.sum())} documents;", {a: f"KL {S[a].sum() / n.sum():.6f} top-1 {100 * t[a].sum() / n.sum():.3f} %" for a in X})
    for a, b in (("main", "base"), ("I", "base"), ("S", "base"), ("A", "base"), ("I", "S"), ("A", "I")):
        s = stat([S[a][u]], [S[b][u]]); p = top1(t[a][u], t[b][u], n[u]); q = tails(X[a][m, 0], X[b][m, 0], dm); mx = float(np.abs(X[a][m, 0] - X[b][m, 0]).max()); res[f"{mn}:{a}/{b}"] = dict(typical=s, top1=p, tails=q, max_row_diff=mx)
        print(f"{a}/{b}: typical {s['hl']:+.3f} % [{s['lo']:+.3f}, {s['hi']:+.3f}] pooled {s['pooled']:+.3f} % | top-1 {p['pp']:+.3f} pp [{p['lo']:+.3f}, {p['hi']:+.3f}] | " + " | ".join(f"p{100 * z['q']:g} {z['b']:.4f} -> {z['a']:.4f} ({z['ratio']:+.2f} % [{z['lo']:+.2f}, {z['hi']:+.2f}])" for z in q) + f" | max row diff {mx:.4g} | >1.5x docs {s['over15']} excess {s['excess']:.3f} %")
json.dump(res, open(out, "w"), indent=1, default=float)
