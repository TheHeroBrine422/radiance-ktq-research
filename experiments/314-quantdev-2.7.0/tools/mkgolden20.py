#!/usr/bin/env python3
"""w328: the first N documents of a radiance-kld-top golden as a golden of their own (same files, truncated): mkgolden20.py SRC DST [N=20]."""
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
k = json.load(open(src + "/kld.json"))
docs = k["docs"][:n]
rows = sum(d["tokens"] - 1 for d in docs)           # rows are tokens - 1 a document (row0 is cumulative)
toks = sum(d["tokens"] for d in docs)
assert docs[-1]["row0"] + docs[-1]["tokens"] - 1 == rows, (docs[-1], rows)
rw = os.path.getsize(src + "/rows.f32") // k["rows"]
tw = os.path.getsize(src + "/top.bin") // k["rows"]
os.makedirs(dst, exist_ok=True)
def cut(name, nbytes):
    with open(src + "/" + name, "rb") as f, open(dst + "/" + name, "wb") as o: o.write(f.read(nbytes))
cut("tokens.i32", toks * 4); cut("gen.u8", rows); cut("rows.f32", rows * rw); cut("top.bin", rows * tw)
k["docs"] = docs; k["rows"] = rows
json.dump(k, open(dst + "/kld.json", "w"))
print("docs", len(docs), "rows", rows, "tokens", toks)
