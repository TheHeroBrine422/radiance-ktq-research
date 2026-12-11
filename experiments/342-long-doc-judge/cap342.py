#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""cap342.py IN_SETS OUT_SETS CAP (colo) -- w342: radiance's TP2 KV pool holds 209,872 tokens (6.4 GiB a card; `kld: document 0 is 249518 tokens and the KV pool holds 209872, so it can never be scored`), so the LD
documents above CAP (205,000) are cut to their head (text: paragraph break; chat: the longest prefix ending at an assistant <|im_end|> followed by a user turn), everything else is untouched: same documents, same xg_ids, same
chunk membership / halves. Recomputes tokens, gen_rows and the dedup numbers of the cut documents (index + golden windows; a prefix cannot add overlap) and rewrites chunk files, chunk table, xg-fin.jsonl(+meta), stats, manifest."""
import collections, hashlib, json, os, re, shutil, sys
import numpy as np
sys.path.insert(0, "/data/xgap/w338/code"); sys.path.insert(0, "/data/xgap/w342/code")
import dd252 as D, genmask181 as G
from transformers import AutoTokenizer
IN, OUT, CAP = sys.argv[1], sys.argv[2], int(sys.argv[3])
TK = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9; S_, E_, A_, NL_ = G.ids(TK)
IX = D.Index("/data/xgap/w252/dd-index.npz"); GW = np.load("/data/xgap/w342/in/goldwin.npz")["vals"]
ids_of = lambda t: TK(t, add_special_tokens=False)["input_ids"]


def cut(d):
    if d["kind"] == "text":
        text = d["prompt"]; tc = int(CAP * len(text) / d["tokens"] * 0.97)
        for _ in range(10):
            piece = text[:tc]; e = piece.rfind("\n\n")
            if e > 0.6 * tc: piece = piece[:e]
            else:
                e = piece.rfind("\n")
                if e > 0.6 * tc: piece = piece[:e]
            piece = piece.rstrip("\n"); n = len(ids_of(piece))
            if n <= CAP: return piece, n
            tc = int(tc * 0.97 * CAP / n)
        raise RuntimeError("cut failed")
    ends = [m.end() for m in re.finditer(r"<\|im_end\|>\n(?=<\|im_start\|>user)", d["prompt"])]; lo, hi, best = 0, len(ends) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2; piece = d["prompt"][:ends[mid]].rstrip("\n"); n = len(ids_of(piece))
        if n <= CAP: best = (piece, n); lo = mid + 1
        else: hi = mid - 1
    return best


def evaluate(ids, kind):
    if kind == "chat":
        gen = G.doc_gen(ids, S_, E_, A_, NL_); w = D.windows(ids); w = w[gen[np.arange(len(w)) + D.K - 1] == 1]
    else: w = D.windows(ids)
    s = w[(w & np.uint64(3)) == 0]; i = np.searchsorted(IX.vals, s); i[i >= len(IX.vals)] = 0
    he = int(((IX.vals[i] == s) & (IX.cnt[i] < D.BOILER) & (IX.cnt[i] >= 1)).sum()); g = w[(w & np.uint64(15)) == 0]; j = np.searchsorted(GW, g); j[j >= len(GW)] = 0; hg = int((GW[j] == g).sum())
    return {"windows": len(s), "ext_hits": he, "ext_frac": round(he / max(len(s), 1), 4), "gold_hits": hg, "gold_frac": round(hg / max(len(g), 1), 4)}


os.makedirs(f"{OUT}/docs", exist_ok=True); chunks = json.load(open(f"{IN}/docs/xg-fin.chunks.json")); man = {json.loads(l)["xg_id"]: json.loads(l) for l in open(f"{IN}/manifest.jsonl")}
allitems = []; info = []; changed = []
for ch in chunks:
    items = [json.loads(l) for l in open(f"{IN}/docs/{ch['file']}")]
    for d in items:
        if d["tokens"] > CAP:
            old = d["tokens"]; piece, n = cut(d); ids = np.asarray(ids_of(piece), np.int64); d["prompt"] = piece; d["tokens"] = n
            d["gen_rows"] = int(G.doc_gen(ids, S_, E_, A_, NL_)[1:].sum()); dd = evaluate(ids, d["kind"]); m = man[d["xg_id"]]
            m.update(tokens=n, tokens_orig_before_cap=old, gen_rows=d["gen_rows"], cut=True); m["dd"].update(dd); m["extra"] = dict(m.get("extra") or {}, cap342=CAP)
            changed.append((d["xg_id"], d["cell"], old, n, dd))
            print(d["xg_id"], d["cell"], old, "->", n, "scored", d["gen_rows"], dd, flush=True)
    for fn, wp in ((ch["file"], True), (ch["file"] + ".meta.jsonl", False)):
        with open(f"{OUT}/docs/{fn}.part", "w") as f:
            for d in items:
                row = {k: d[k] for k in ("source", "category", "kind", "xg_id", "cell", "tokens", "gen_rows", "half")}
                if wp: row["prompt"] = d["prompt"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(f"{OUT}/docs/{fn}.part", f"{OUT}/docs/{fn}")
    info.append({"k": ch["k"], "file": ch["file"], "docs": len(items), "tokens": sum(d["tokens"] for d in items), "max_tokens": max(d["tokens"] for d in items), "rows": sum(d["tokens"] - 1 for d in items), "gen_rows": sum(d["gen_rows"] for d in items)})
    allitems += items
for fn, wp in (("xg-fin.jsonl", True), ("xg-fin.jsonl.meta.jsonl", False)):
    with open(f"{OUT}/docs/{fn}.part", "w") as f:
        for d in allitems:
            row = {k: d[k] for k in ("source", "category", "kind", "xg_id", "cell", "tokens", "gen_rows", "half")}
            if wp: row["prompt"] = d["prompt"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(f"{OUT}/docs/{fn}.part", f"{OUT}/docs/{fn}")
json.dump(info, open(f"{OUT}/docs/xg-fin.chunks.json", "w"), indent=1)
docs = list(man.values()); cats = collections.defaultdict(lambda: [0, 0, 0])
for d in docs: c = cats[d["cell"]]; c[0] += 1; c[1] += d["tokens"]; c[2] += d["gen_rows"]
st = {"docs": len(docs), "tokens": sum(d["tokens"] for d in docs), "gen_rows": sum(d["gen_rows"] for d in docs), "max_tokens": max(d["tokens"] for d in docs), "cut_docs": sum(bool(d["cut"]) for d in docs), "cap": CAP,
      "halves": {h: {"docs": sum(d["half"] == h for d in docs), "tokens": sum(d["tokens"] for d in docs if d["half"] == h), "gen_rows": sum(d["gen_rows"] for d in docs if d["half"] == h)} for h in "AB"},
      "cells": {k: {"docs": v[0], "tokens": v[1], "gen_rows": v[2]} for k, v in sorted(cats.items())}, "chunks": info}
json.dump(st, open(f"{OUT}/docs/xg-fin.stats.json", "w"), indent=1)
with open(f"{OUT}/manifest.jsonl", "w") as f:
    for d in sorted(docs, key=lambda d: d["xg_id"]): f.write(json.dumps(d, ensure_ascii=False) + "\n")
shutil.copy(f"{IN}/halves.json", f"{OUT}/halves.json"); shutil.copy(f"{IN}/rejects.jsonl", f"{OUT}/rejects.jsonl")
print(json.dumps({k: v for k, v in st.items() if k != "chunks"}, indent=1)); [print(c) for c in info]
