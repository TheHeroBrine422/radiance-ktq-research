"""subref.py REF OUT N -- the first N documents of a recorded reference as a reference of their own (quick checks)."""
import json, os, sys
import numpy as np
R, O, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(O, exist_ok=True); m = json.load(open(R + "/kld.json")); m["docs"] = m["docs"][:N]; m["rows"] = n = sum(d["tokens"] - 1 - d["score_from"] for d in m["docs"]); t = sum(d["tokens"] for d in m["docs"])
for f, b in (("tokens.i32", t * 4), ("top.bin", n * m["top"] * 8), ("rows.f32", n * 12)):
    with open(f"{R}/{f}", "rb") as a, open(f"{O}/{f}", "wb") as c: c.write(a.read(b))
if "corpus_fnv1a64" in m: pass
json.dump(m, open(O + "/kld.json", "w")); print(N, "documents", n, "rows", [d["source"] for d in m["docs"]])
