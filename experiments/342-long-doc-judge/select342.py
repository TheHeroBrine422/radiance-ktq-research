#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""select342.py OUTDIR (colo) -- w342: dedup + select the long-document judge slice LD from the candidates of collect342.py / repos342.py (/data/xgap/w342/cand/*.jsonl) and write it in chain232's input layout.
Dedup = select338's rule on 13-gram windows (dd252 index of calib + public + xcorp-v1 + xgap-v1; goldwin = every golden / training token file on box2, /data/xgap/w342/in/goldwin.npz, rebuilt 12-11 over 52 files),
thresholds SCALED FOR LENGTH (select338's absolute window counts are for <= 16k-token documents): text rejected at >= 3 % sampled windows in the index (or in documents already accepted), >= 2 % golden windows;
chat / agent documents (windows ending in assistant tokens only) at >= 30 % / >= 10 %. Every candidate's numbers go to rejects / manifest. Quotas per cell, round robin over sources, seeded.
Halves A / B: stratified by (cell, length band), sha256-ordered alternation. Outputs OUT/docs/xg-fin.c<k>.jsonl (+ meta; chunk 0 = the single longest document), xg-fin.jsonl, chunks.json, stats.json, manifest.jsonl, halves.json, rejects.jsonl."""
import argparse, collections, glob, hashlib, json, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/data/xgap/w338/code")
import dd252 as D
import genmask181 as G
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=342); ap.add_argument("--chunk-tokens", type=int, default=900_000)
ap.add_argument("--index", default="/data/xgap/w252/dd-index.npz"); ap.add_argument("--inp", default="/data/xgap/w342/in"); ap.add_argument("--cand", default="/data/xgap/w342/cand")
ap.add_argument("--quota", default="agentic:20,long-chat:8,long-code:14,books:12,math-tech:14"); ap.add_argument("--max-tokens-total", type=int, default=7_500_000)
ap.add_argument("--cap", type=int, default=0, help="fallback: cut every candidate to <= CAP tokens (head, paragraph / assistant-turn boundary) before dedup; 0 = keep (<= 250k already)")
a = ap.parse_args()
from transformers import AutoTokenizer
TK = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9
S_, E_, A_, NL_ = G.ids(TK)
IX = D.Index(a.index); GW = np.load(f"{a.inp}/goldwin.npz")["vals"]
ACC = collections.Counter()
CELL = {"pg19": "books", "gutenberg": "books", "libretexts": "books", "doab": "math-tech", "arxiv": "math-tech", "wildchat": "long-chat"}   # libretexts candidates are humanities texts (classic literature, philosophy, law); doab = scholarly / technical books
LIM = {"text": (0.03, 0.02), "chat": (0.30, 0.10)}      # (index / internal fraction, golden-window fraction)


def cell_of(r):
    if r.get("cell"): return r["cell"]
    s = r["src_id"]
    if s in CELL: return CELL[s]
    return "agentic"          # agent--* dirs, swe-*


def evaluate(ids, kind):
    if kind == "chat":
        gen = G.doc_gen(ids, S_, E_, A_, NL_); w = D.windows(ids); pos = np.arange(len(w)) + D.K - 1; w = w[gen[pos] == 1]
    else: w = D.windows(ids)
    s = w[(w & np.uint64(3)) == 0]; n = len(s); fe = fi = fg = 0.0; he = hi = hg = 0
    if n:
        i = np.searchsorted(IX.vals, s); i[i >= len(IX.vals)] = 0
        found = (IX.vals[i] == s) & (IX.cnt[i] < D.BOILER) & (IX.cnt[i] >= 1); he = int(found.sum()); fe = he / n
        hi = sum(1 for x in s.tolist() if 0 < ACC.get(x, 0) < 3); fi = hi / n
    g = w[(w & np.uint64(15)) == 0]
    if len(g):
        j = np.searchsorted(GW, g); j[j >= len(GW)] = 0; hg = int((GW[j] == g).sum()); fg = hg / len(g)
    lim, glim = LIM["chat" if kind == "chat" else "text"]
    ok = not (fe >= lim or fi >= lim or fg >= glim)
    return ok, {"windows": n, "ext_hits": he, "ext_frac": round(fe, 4), "int_hits": hi, "int_frac": round(fi, 4), "gold_hits": hg, "gold_frac": round(fg, 4)}


def cap_cut(r, cap):
    """--cap: same cutters as collect342.py (text: head at a paragraph break; chat: longest prefix ending at an assistant <|im_end|> followed by a user turn)"""
    import re
    if r["tokens"] <= cap: return
    ids_of = lambda t: TK(t, add_special_tokens=False)["input_ids"]
    if r["kind"] == "text":
        text = r["prompt"]; cpt = len(text) / r["tokens"]; tc = int(cap * cpt * 0.97)
        for _ in range(10):
            piece = text[:tc]; e = piece.rfind("\n\n")
            if e > 0.6 * tc: piece = piece[:e]
            piece = piece.rstrip("\n"); m = len(ids_of(piece))
            if m <= cap: break
            tc = int(tc * 0.97 * cap / m)
        best = (piece, m) if m <= cap else None
    else:
        ends = [m_.end() for m_ in re.finditer(r"<\|im_end\|>\n(?=<\|im_start\|>user)", r["prompt"])]; lo, hi, best = 0, len(ends) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2; piece = r["prompt"][:ends[mid]].rstrip("\n"); m = len(ids_of(piece))
            if m <= cap: best = (piece, m); lo = mid + 1
            else: hi = mid - 1
    if best is None or best[1] < 65536: r["tokens"] = 0; return
    r["tokens_orig"] = r.get("tokens_orig", r["tokens"]); r["prompt"], r["tokens"] = best; r["cut"] = True


def shorten_repo(r, rng):
    """repos are not naturally bounded: cut the block at a file boundary to a seeded log-uniform target in [65,536, tokens] (recording cost); offsets from repos342.py"""
    import math
    offs = r["extra"].get("file_offsets")
    if not offs: return
    target = int(math.exp(rng.uniform(math.log(65536), math.log(max(r["tokens"], 65537)))))
    cand = sorted(o for o in offs if o > 0); full = r["prompt"]; tot = r["tokens"]
    est = [o / len(full) * tot for o in cand]; ok = [o for o, e in zip(cand, est) if e <= target]
    cut = max(ok) if ok else cand[0]
    for o in [cut] + [c for c in cand if c > cut]:                      # the char -> token estimate is rough: step to the next file boundary until the real count is >= 65,536
        piece = full[:o].rstrip("\n"); n = len(TK(piece, add_special_tokens=False)["input_ids"])
        if n >= 65536: break
    else: return
    r["prompt"] = piece; r["tokens_orig"] = tot; r["cut"] = True; r["tokens"] = n; r["extra"] = {k: v for k, v in r["extra"].items() if k != "file_offsets"}


def load():
    recs = []
    for f in sorted(glob.glob(f"{a.cand}/*.jsonl")):
        for l in open(f):
            r = json.loads(l); r["cell"] = cell_of(r); recs.append(r)
    return recs


def main():
    t0 = time.time(); recs = load(); print(len(recs), "candidates", collections.Counter(r["cell"] for r in recs), flush=True)
    quota = {k: int(v) for k, v in (x.split(":") for x in a.quota.split(","))}
    byc = collections.defaultdict(lambda: collections.defaultdict(list)); rng = random.Random(a.seed)
    for r in recs: byc[r["cell"]][r["src_id"]].append(r)
    for c in byc:
        for v in byc[c].values(): rng.shuffle(v)
    acc, rej = [], []
    for cell, n in quota.items():
        srcs = sorted(byc[cell]); rng.shuffle(srcs); got = 0; k = 0
        while got < n and any(byc[cell][s] for s in srcs):
            s = srcs[k % len(srcs)]; k += 1
            if not byc[cell][s]: continue
            r = byc[cell][s].pop()
            if r["src_id"].startswith("repo--"): shorten_repo(r, rng)
            if a.cap: cap_cut(r, a.cap)
            if r["tokens"] < 65536: continue
            ids = np.asarray(TK(r["prompt"], add_special_tokens=False)["input_ids"], np.int64)
            if len(ids) != r["tokens"]: print("token count differs", r["oid"], len(ids), r["tokens"])
            ok, info = evaluate(ids, r["kind"])
            gr = int(G.doc_gen(ids, S_, E_, A_, NL_)[1:].sum())
            row = {k_: r[k_] for k_ in r if k_ != "prompt"}; row.update(dd=info, gen_rows=gr, tokens=len(ids))
            if not ok: row["reason"] = "dup"; rej.append(row); continue
            if gr < 1000: row["reason"] = "few-gen-rows"; rej.append(row); continue
            for x in set(D.sampled(ids).tolist()): ACC[x] += 1
            r["tokens"] = len(ids); r["gen_rows"] = gr; r["dd"] = info; acc.append(r); got += 1
            print(f"{cell}: accepted {r['oid']} {len(ids)} tokens ({got}/{n}) dd {info['ext_frac']}/{info['gold_frac']}; {time.time() - t0:.0f}s", flush=True)
        print(f"== {cell}: {got}/{n} (candidate pool {sum(len(v) for v in byc[cell].values()) + got + sum(1 for x in rej if x['cell'] == cell)})", flush=True)
    tot = sum(r["tokens"] for r in acc); print("accepted", len(acc), "docs", tot, "tokens", flush=True)
    halves(acc); write_set(acc, rej)


def halves(docs):
    st = collections.defaultdict(list)
    for d in docs: st[(d["cell"], 0 if d["tokens"] < 100_000 else 1 if d["tokens"] < 160_000 else 2)].append(d)
    for k, v in sorted(st.items()):
        v.sort(key=lambda d: hashlib.sha256(f"342-half:{d['oid']}".encode()).hexdigest())
        b = int(hashlib.sha256(f"342-hb:{k}".encode()).hexdigest(), 16) & 1
        for i, d in enumerate(v): d["half"] = "AB"[(i + b) % 2]


def write_set(docs, rej):
    od = f"{a.out}/docs"; os.makedirs(od, exist_ok=True)
    docs = sorted(docs, key=lambda d: (-d["tokens"], d["oid"]))
    for i, d in enumerate(docs): d["xg_id"] = f"f342-ld-{i:04d}"
    chunks = [[docs[0]]]; acc = 0
    for d in docs[1:]:
        if len(chunks) > 1 and acc >= a.chunk_tokens: chunks.append([]); acc = 0
        if len(chunks) == 1: chunks.append([]); acc = 0
        chunks[-1].append(d); acc += d["tokens"]

    def wr(path, items, with_prompt):
        with open(path + ".part", "w") as f:
            for d in items:
                row = {"source": d["source"], "category": d["category"], "kind": d["kind"], "xg_id": d["xg_id"], "cell": d["cell"], "tokens": d["tokens"], "gen_rows": d["gen_rows"], "half": d["half"]}
                if with_prompt: row["prompt"] = d["prompt"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(path + ".part", path)
    info = []; allitems = []
    for k, ch in enumerate(chunks):
        fn = f"xg-fin.c{k}.jsonl"; items = [dict(d, chunk=k) for d in ch]
        wr(f"{od}/{fn}", items, True); wr(f"{od}/{fn}.meta.jsonl", items, False)
        info.append({"k": k, "file": fn, "docs": len(ch), "tokens": sum(d["tokens"] for d in ch), "max_tokens": max(d["tokens"] for d in ch), "rows": sum(d["tokens"] - 1 for d in ch), "gen_rows": sum(d["gen_rows"] for d in ch)})
        allitems += items
    wr(f"{od}/xg-fin.jsonl", allitems, True); wr(f"{od}/xg-fin.jsonl.meta.jsonl", allitems, False)
    json.dump(info, open(f"{od}/xg-fin.chunks.json", "w"), indent=1)
    cats = collections.defaultdict(lambda: [0, 0, 0])
    for d in docs: c = cats[d["cell"]]; c[0] += 1; c[1] += d["tokens"]; c[2] += d["gen_rows"]
    st = {"docs": len(docs), "tokens": sum(d["tokens"] for d in docs), "gen_rows": sum(d["gen_rows"] for d in docs), "max_tokens": max(d["tokens"] for d in docs), "cut_docs": sum(bool(d["cut"]) for d in docs),
          "halves": {h: {"docs": sum(d["half"] == h for d in docs), "tokens": sum(d["tokens"] for d in docs if d["half"] == h), "gen_rows": sum(d["gen_rows"] for d in docs if d["half"] == h)} for h in "AB"},
          "cells": {k: {"docs": v[0], "tokens": v[1], "gen_rows": v[2]} for k, v in sorted(cats.items())}, "chunks": info}
    json.dump(st, open(f"{od}/xg-fin.stats.json", "w"), indent=1)
    with open(f"{a.out}/manifest.jsonl", "w") as f:
        for d in docs: f.write(json.dumps({k: d[k] for k in d if k != "prompt"}, ensure_ascii=False) + "\n")
    with open(f"{a.out}/rejects.jsonl", "w") as f:
        for d in rej: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    json.dump({"A": [d["xg_id"] for d in docs if d["half"] == "A"], "B": [d["xg_id"] for d in docs if d["half"] == "B"]}, open(f"{a.out}/halves.json", "w"))
    print(json.dumps({k: v for k, v in st.items() if k != "chunks"}, indent=1), flush=True)


if __name__ == "__main__": main()
