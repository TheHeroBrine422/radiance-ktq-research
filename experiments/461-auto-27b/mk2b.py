#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mk2b.py (box2, CPU): FIT2B = the first 100 documents (first 1,024 tokens) of the stopped 2B loop's slice L, corrected mask: only for the two-path check of AUTO's code, no result is read from it"""
import json, os
import numpy as np
I, O = "/hero/q27/w464/data/L", "/hero/q27/w475/slices/FIT2B"; os.makedirs(O, exist_ok=True); m = json.load(open(I + "/kld.json")); t = np.memmap(I + "/tokens.i32", np.int32, "r"); K = m["top"]; top = np.memmap(I + "/top.bin", np.uint8, "r").reshape(-1, 8 * K); r = np.memmap(I + "/rows.f32", np.float32, "r").reshape(-1, 3); g = np.memmap(I + "/gen.u8.model", np.uint8, "r"); assert len(top) == len(r) == len(g) == m["rows"]
T, A, B, C, M, at, row = [], [], [], [], [], 0, 0
for d in m["docs"][:100]:
    n = min(1024, d["tokens"]); a = d["row0"]; assert d["score_from"] == 0; T.append(t[at:at + n]); at += d["tokens"]; A.append(top[a:a + n - 1]); B.append(r[a:a + n - 1]); C.append(g[a:a + n - 1]); M.append({**d, "tokens": n, "row0": row}); row += n - 1
for f, x in (("tokens.i32", T), ("top.bin", A), ("rows.f32", B), ("gen.u8", C)): np.concatenate(x).tofile(f"{O}/{f}")
json.dump({"rows": row, "top": K, "slice": "FIT2B", "docs": M}, open(O + "/kld.json", "w")); print(len(M), "documents", sum(x["tokens"] for x in M), "tokens", int(np.concatenate(C).sum()), "scored")
