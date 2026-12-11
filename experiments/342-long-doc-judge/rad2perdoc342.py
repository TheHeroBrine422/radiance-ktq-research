#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""rad2perdoc342.py ROWS OUT.json (box2) -- w342: per-document scored KL sums of a radiance --kld-ref read of the LD-A sub-golden (/data/q27/pools342/ldA-sub/golden) in ev342's file layout
(docs = [{i, tokens, rows, kl_sum}], i = the document's index in the full LD golden = its position in xg_id order, rows = scored rows (gen mask), kl_sum = sum of the KL column over them).
ROWS = the read's .rows file (4 float32 a row, column 0 = KL; cmp214.doc_sums' layout)."""
import json, sys
import numpy as np
G = "/data/q27/pools342/ldA-sub/golden"; m = json.load(open(f"{G}/kld.json")); gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
K = np.fromfile(sys.argv[1], np.float32).reshape(-1, 4); assert len(K) == m["rows"], (len(K), m["rows"]); assert np.isfinite(K[:, 0]).all()
meta = [json.loads(l) for l in open("/data/q27/pools342/ld/golden/corpus.meta.jsonl")]
docs = []; BANDS = [(0, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (65536, 131072), (131072, 10 ** 9)]; NAMES = ["0-8k", "8-16k", "16-32k", "32-64k", "64-128k", "128k+"]; bands = {}
for d in m["docs"]:
    sl = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]); g = gen[sl]; i = d["orig"]
    assert meta[i]["xg_id"] == f"f342-ld-{i:04d}", (i, meta[i]["xg_id"])
    docs.append({"i": i, "tokens": d["tokens"], "rows": int(g.sum()), "kl_sum": float(K[sl, 0][g].astype(np.float64).sum())})
    pos = np.arange(len(g)) + 1                                     # row j predicts token j + 1: its context length is j + 1
    for (lo, hi), nm in zip(BANDS, NAMES):
        sel = g & (pos >= lo) & (pos < hi)
        if sel.any(): b = bands.setdefault(f"{meta[i]['cell']}|{nm}", [0, 0.0]); b[0] += int(sel.sum()); b[1] += float(K[sl, 0][sel].astype(np.float64).sum())
        if sel.any(): b = bands.setdefault(f"all|{nm}", [0, 0.0]); b[0] += int(sel.sum()); b[1] += float(K[sl, 0][sel].astype(np.float64).sum())
rows = sum(d["rows"] for d in docs); json.dump({"set": "ldA", "source": sys.argv[1], "rows": rows, "kl_row": sum(d["kl_sum"] for d in docs) / rows, "docs": docs, "bands": bands}, open(sys.argv[2], "w"))
print(f"{len(docs)} docs, {rows} scored rows, mean scored KL {sum(d['kl_sum'] for d in docs) / rows:.6f}")
