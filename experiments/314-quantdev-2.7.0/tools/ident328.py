#!/usr/bin/env python3
"""w328 ident328.py GOLDEN OUT.json PAIR... -- PAIR = NAME_A:NAME_B (scores/NAME.json.rows under /data/w328): per pair the whole-model mean KL of each arm on the scored
positions (gen mask), their difference, the max per-row |dKL| (all rows, and scored rows), and whether the .rows files are byte-identical."""
import json, sys, hashlib
import numpy as np
G, out, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
gen = np.fromfile(f"{G}/gen.u8", np.uint8).astype(bool)
def rows(n): return np.fromfile(f"/data/w328/scores/{n}.json.rows", np.float32).reshape(-1, 4)
def sha(n): return hashlib.sha256(open(f"/data/w328/scores/{n}.json.rows", "rb").read()).hexdigest()[:16]
res = {"golden": G, "scored_positions": int(gen.sum()), "pairs": {}}
for p in pairs:
    a, b = p.split(":"); A, B = rows(a), rows(b)
    ka, kb = A[gen, 0].astype(np.float64), B[gen, 0].astype(np.float64)
    r = {"mean_kl_a": float(ka.mean()), "mean_kl_b": float(kb.mean()), "mean_diff": float(kb.mean() - ka.mean()),
         "max_row_diff_scored": float(np.abs(ka - kb).max()), "max_row_diff_all": float(np.abs(A[:, 0].astype(np.float64) - B[:, 0]).max()),
         "all_columns_max_diff": float(np.abs(A.astype(np.float64) - B).max()), "rows_byte_identical": bool(sha(a) == sha(b)), "sha_a": sha(a), "sha_b": sha(b)}
    res["pairs"][p] = r
    print(f"{p}: KL {r['mean_kl_a']:.8f} vs {r['mean_kl_b']:.8f}  diff {r['mean_diff']:+.2e}  max row diff {r['max_row_diff_scored']:.2e} (scored) {r['max_row_diff_all']:.2e} (all)  byte-identical {r['rows_byte_identical']}")
json.dump(res, open(out, "w"), indent=1)
