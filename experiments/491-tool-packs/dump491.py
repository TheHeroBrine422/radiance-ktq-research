#!/usr/bin/env python3
"""dump491.py GOLDEN OUT.npz DOCS.json...: tokens, scored positions and the bf16 teacher's view (top-1, its probability, log-prob of the reference's own
next token; nan = outside the stored top-K) of the listed golden documents. CPU only."""
import json, sys
import numpy as np
gdir, out, lists = sys.argv[1], sys.argv[2], sys.argv[3:]
m = json.load(open(f"{gdir}/kld.json")); docs = m["docs"]; K = int(m.get("top", 512))
tok = np.memmap(f"{gdir}/tokens.i32", np.int32, "r"); gen = np.memmap(f"{gdir}/gen.u8", np.uint8, "r")
top = np.memmap(f"{gdir}/top.bin", np.dtype([("id", "<i4"), ("lp", "<f4")]), "r", shape=(m["rows"], K))
off = np.concatenate([[0], np.cumsum([d["tokens"] for d in docs])])
res = {}; meta = []
for lst in lists:
    name = lst.rsplit("/", 1)[-1].split(".")[0]
    for i in json.load(open(lst)):
        d = docs[i]; ids = np.array(tok[off[i]:off[i] + d["tokens"]])
        j = np.arange(d["score_from"], d["tokens"] - 1); r = d["row0"] + j - d["score_from"]
        keep = np.asarray(gen[r]).astype(bool); j, r = j[keep], r[keep]
        t = np.array(top[r]); best = t["lp"].argmax(1); rows = np.arange(len(r))
        hit = t["id"] == ids[j + 1][:, None]
        res[f"tok_{i}"] = ids; res[f"j_{i}"] = j
        res[f"ttop_{i}"] = t["id"][rows, best]; res[f"tp_{i}"] = np.exp(t["lp"][rows, best])
        res[f"tlp_{i}"] = np.where(hit.any(1), (t["lp"] * hit).sum(1), np.nan)
        meta.append({"i": i, "list": name, "source": d["source"]})
np.savez_compressed(out, meta=json.dumps(meta), **res)
print(len(meta), "documents")
