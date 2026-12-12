#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""hist354.py MULTI_DIR OUT.npz [--slices-re RE] (w354) -- the V3 search history (#183's coordinator dir: evals.jsonl = every candidate's mix, results.jsonl = its
read, docs/<tag>-<slice>.json = per-document [KL sum, scored rows] per part) as one compact dataset for the price model:
  per eval  tag, size band, slice, donors / act key, K per unit (the 336 container weights, sorted), pooled KL, positions, stopped flag;
  per eval  per-document KL sums and rows (parts concatenated in their stored order; -1 rows where an early-stopped eval never scored the document).
Only SEARCH-role slices (default: s173*, s186*, s190*, s195s*, s195c*: fit / search pool documents); final750 / ver3* / t183 / t186n are dropped (verify / test docs)."""
import argparse, json, os, re
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("multi"); ap.add_argument("out"); ap.add_argument("--slices-re", default=r"^s(173|186|190|195s|195c)")
a = ap.parse_args()
mixes = {}
for l in open(os.path.join(a.multi, "evals.jsonl")):
    d = json.loads(l); mixes[d["tag"]] = d["mix"]
units = None; rows = []
rx = re.compile(a.slices_re)
for l in open(os.path.join(a.multi, "results.jsonl")):
    r = json.loads(l)
    if r.get("fail") or "slice" not in r or not rx.search(r["slice"]): continue
    m = mixes.get(r["tag"].split("-", 1)[1] if r["tag"] not in mixes and r["tag"].split("-", 1)[1] in mixes else r["tag"])
    if m is None: continue
    if units is None: units = sorted(m["levels"])
    assert sorted(m["levels"]) == units
    K = [float(m["levels"][u].split("-k")[-1].split("-")[0]) for u in units]
    f = os.path.join(a.multi, "docs", f"{r['tag']}-{r['slice']}.json")
    docs = None
    if os.path.exists(f):
        z = json.load(open(f)); docs = [x for p in sorted(z) for x in z[p]]
    sz = re.search(r"v3s183-([0-9.]+)-", r["tag"])
    rows.append({"tag": r["tag"], "size": float(sz.group(1)) if sz else -1.0, "slice": r["slice"], "don": json.dumps([m.get("donors"), m.get("act")], sort_keys=True),
                 "K": K, "kld": r["kld"], "pos": r["positions"], "stopped": bool(r.get("stopped")), "docs": docs, "t": r.get("t", "")})
nd = {}
for x in rows:
    if x["docs"] is not None: nd[x["slice"]] = max(nd.get(x["slice"], 0), len(x["docs"]))
D = max(nd.values())
ks = np.zeros((len(rows), D)); kr = -np.ones((len(rows), D))
for i, x in enumerate(rows):
    for j, v in enumerate(x["docs"] or []):
        if v is None: continue
        ks[i, j], kr[i, j] = v[0], v[1]
dons = sorted({x["don"] for x in rows})
np.savez_compressed(a.out, units=np.array(units), tag=np.array([x["tag"] for x in rows]), size=np.array([x["size"] for x in rows]), slice=np.array([x["slice"] for x in rows]),
                    don=np.array([dons.index(x["don"]) for x in rows]), dons=np.array(dons), K=np.array([x["K"] for x in rows], np.float32), kld=np.array([x["kld"] for x in rows]),
                    pos=np.array([x["pos"] for x in rows]), stopped=np.array([x["stopped"] for x in rows]), t=np.array([x["t"] for x in rows]),
                    doc_kl=ks.astype(np.float32), doc_rows=kr.astype(np.int32), has_docs=np.array([x["docs"] is not None for x in rows]))
print(f"{len(rows)} evals on {len(nd)} slices, {len(units)} units, {sum(x['stopped'] for x in rows)} stopped, docs for {sum(x['docs'] is not None for x in rows)}; max docs {D}")
