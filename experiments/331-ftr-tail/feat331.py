#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""feat331.py OUT.json -- per-document features of (a) the FTR training mix (w214 chunks xc8k-b2-c0/c1, tr32k-b2-c0 + calib train214 docs, first
8192 tokens, the w214 gen masks = what qad323 trains on) and (b) the half-A documents of F-CX / F-XC (pools314 goldens + gen masks; half B is
never indexed: only the halves/*A.json lists are read).
Per document: source, category, kind, tokens (capped), scored rows, scored segments (contiguous gen runs = scored assistant turns in chats),
teacher mean NLL of the written token and mean entropy over scored rows, the share of scored rows past token 2048. Run on box2 (CPU, nice)."""
import json, sys, os
import numpy as np

sys.path.insert(0, "/data/q27/w323/code/tools/qad/qad181")
import data181 as D  # noqa: E402

Q = "/data/q27"; CAP = 8192; OUT = sys.argv[1]


def feats(g, i, cap=None):
    n = g.ntok(i) if cap is None else min(cap, g.ntok(i))
    j, r = g.scored(i, 0, n)
    f = {"tokens": int(n), "rows": int(len(j))}
    if len(j) == 0: return f
    seg = 1 + int((np.diff(j) > 1).sum())
    rw = np.asarray(g.rows[r[0]:r[-1] + 1])[r - r[0]]
    f.update({"segs": seg, "nll": float(rw[:, 0].mean()), "ent": float(rw[:, 1].mean()), "tail": float(rw[:, 2].mean()),
              "late_share": float((j >= 2048).mean()), "mean_pos": float(j.mean())})
    return f


res = {"train": [], "eval": {}}
for d in open(f"{Q}/w214/chunks214.txt").read().split():
    name = os.path.basename(d.rstrip("/")); g = D.Gold(d, genfile=f"{Q}/w214/genmask/{name}.u8")
    meta = [json.loads(l) for l in open(f"{d}/corpus.meta.jsonl")]
    for i in range(len(g.docs)):
        f = feats(g, i, CAP)
        if f["rows"] < 16: continue
        m = meta[i]; f.update({"set": name, "source": m.get("source"), "category": m.get("category"), "session": m.get("session")}); res["train"].append(f)
P = json.load(open(f"{Q}/w214/pools214.json")); take = [i for i, p in enumerate(P["pool"]) if p == "train214"]
gc = D.Gold(f"{Q}/challenge/golden/calib", "calib", genfile=f"{Q}/w214/genmask/calib.u8" if os.path.exists(f"{Q}/w214/genmask/calib.u8") else None)
cmeta = {}
with open(f"{Q}/challenge/corpus/calib.jsonl") as fh:
    for k, l in enumerate(fh):
        if k in set(take):
            x = json.loads(l); cmeta[k] = {"source": x.get("source"), "category": x.get("category"), "kind": x.get("kind")}
for i in take:
    f = feats(gc, i, CAP); f.update({"set": "calib"}, **cmeta[i]); res["train"].append(f)
for p in ("cx", "xc"):
    g = D.Gold(f"{Q}/pools314/{p}/golden", p, genfile=f"{Q}/pools314/{p}/gen.u8")
    meta = [json.loads(l) for l in open(f"{Q}/pools314/{p}/corpus.jsonl.meta.jsonl")]
    A = json.load(open(f"{Q}/w323/halves/{p}A.json")); res["eval"][p] = {}
    for i in A:
        assert meta[i]["half"] == "A"
        f = feats(g, i); f.update({k: meta[i][k] for k in ("source", "category", "kind", "cell", "xg_id")}); res["eval"][p][i] = f
json.dump(res, open(OUT + ".part", "w")); os.replace(OUT + ".part", OUT)
print(len(res["train"]), {p: len(v) for p, v in res["eval"].items()})
