#!/usr/bin/env python3
"""pick_small.py GOLDEN OUTDIR MAXTOK -- golden_pick.py without a corpus: the documents of a golden with at most MAXTOK tokens, whole (dad1's 16 GB KV pool holds 16,448 tokens; the public
golden has documents up to 245k tokens)."""
import json, os, sys
import numpy as np
g, od, maxtok = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = json.load(open(f"{g}/kld.json")); top = m["top"]
toks = np.memmap(f"{g}/tokens.i32", np.int32, "r"); tb = np.memmap(f"{g}/top.bin", np.uint8, "r").reshape(m["rows"], top * 8)
rw = np.memmap(f"{g}/rows.f32", np.float32, "r").reshape(m["rows"], 3); gen = np.fromfile(f"{g}/gen.u8", np.uint8)
toff = np.concatenate([[0], np.cumsum([d["tokens"] for d in m["docs"]])])
os.makedirs(od, exist_ok=True)
docs, T, TB, RW, GN, r = [], [], [], [], [], 0
for i, d in enumerate(m["docs"]):
    if d["tokens"] > maxtok: continue
    nt, sf = d["tokens"], d["score_from"]; n = nt - 1 - sf
    if n <= 0: continue
    T.append(np.asarray(toks[toff[i]:toff[i] + nt])); TB.append(np.asarray(tb[d["row0"]:d["row0"] + n])); RW.append(np.asarray(rw[d["row0"]:d["row0"] + n])); GN.append(gen[d["row0"]:d["row0"] + n])
    docs.append({"source": d["source"], "tokens": nt, "score_from": sf, "row0": r, "orig": i}); r += n
np.concatenate(T).tofile(f"{od}/tokens.i32"); np.concatenate(TB).tofile(f"{od}/top.bin"); np.concatenate(RW).tofile(f"{od}/rows.f32"); np.concatenate(GN).tofile(f"{od}/gen.u8")
mm = dict(m); mm["rows"] = r; mm["docs"] = docs; json.dump(mm, open(f"{od}/kld.json", "w"))
print(f"{len(docs)} of {len(m['docs'])} documents, {r} rows, scored {int(np.concatenate(GN).sum())}")
