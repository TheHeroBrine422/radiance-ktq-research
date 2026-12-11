#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""rad2doc345.py SUBGOLDEN ROWS OUT.json (w345) -- per-document scored KL sums of a radiance --kld-ref read of a golden_pick sub-golden, in the python reads' layout
(docs = [{i, tokens, rows, kl_sum}], i = the document's index in the FULL golden (golden_pick's `orig`), rows = scored rows (gen mask)). = w342's rad2perdoc342.py
for any sub-golden (no context bands). ROWS = 4 float32 a row, column 0 = KL."""
import json, sys
import numpy as np
G, ROWS, OUT = sys.argv[1:4]
m = json.load(open(f"{G}/kld.json")); gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
K = np.fromfile(ROWS, np.float32).reshape(-1, 4); assert len(K) == m["rows"], (len(K), m["rows"]); assert np.isfinite(K[:, 0]).all()
docs = []
for d in m["docs"]:
    sl = slice(d["row0"], d["row0"] + d["tokens"] - 1 - d.get("score_from", 0)); g = gen[sl]
    docs.append({"i": d["orig"], "tokens": d["tokens"], "rows": int(g.sum()), "kl_sum": float(K[sl, 0][g].astype(np.float64).sum())})
rows = sum(d["rows"] for d in docs)
json.dump({"source": ROWS, "golden": G, "rows": rows, "kl_row": sum(d["kl_sum"] for d in docs) / rows, "docs": docs}, open(OUT, "w"))
print(f"{OUT}: {len(docs)} docs, {rows} scored rows, mean scored KL {sum(d['kl_sum'] for d in docs) / rows:.6f}")
