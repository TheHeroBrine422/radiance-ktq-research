#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""select338.py (colo) -- w338: build the two fresh judge pools F2-CX / F2-XC (w314 recipe) (documents capped at 16,384 tokens) and write them in chain232's input layout.
  python3 -I select338.py OUTDIR [--seed 338] [--pools cx,xc]
  F2-CX (calib / xgap-like, ~300 docs): xgap-v1 HOLDOUT documents no golden / training set / judge ever used (ids from every corpus.meta.jsonl under box2 /data/q27, used_ids338.py) and not in w314's F-CX / F-XC / F-OOD,
        cell mix = F-CX's xgap cells scaled to 300 (multilingual-text 94 / multilingual-chat 70 / code-langs 52 / tools-other 44 / long-docs 36 / long-chat 22 (only 5 of the 24 unused long chats pass dedup; the others top up the rest)); no calib documents (the unused verify_v31 rest is kept for the V3.1 verification set);
        agent-sessions: every holdout agent session is already used.
  F2-XC (xcorp-like, ~300 docs): xcorp-v1 documents (category quotas of the calib mix as F-XC; no agentic) whose sampled 13-gram windows do not hit ANY golden / training token file on box2 (goldwin338.py, now incl. F-CX / F-XC / F-OOD / LC / P1) and
        that are not near-duplicates of other indexed documents, nor documents of w314's pools.
Documents are cut to <= 16,384 tokens (text: head, at a paragraph break; chats: the longest prefix ending at an assistant <|im_end|> followed by a user turn); a document whose first
assistant turn is longer is skipped. Dedup (dd252's 13-gram index + the golden-window set): see evaluate(). Each pool is split into two halves A / B by document, stratified, deterministic;
the lead picks which half decides. Outputs per pool P in OUT/P/: docs/xg-fin.c<k>.jsonl (+ .meta.jsonl), xg-fin.jsonl (+ meta), xg-fin.chunks.json, xg-fin.stats.json (chain232's names),
OUT/P.manifest.jsonl (no text), OUT/P.halves.json."""
import argparse, collections, hashlib, json, os, random, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dd252 as D
import genmask181 as G

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=338); ap.add_argument("--pools", default="cx,xc")
ap.add_argument("--chunk-tokens", type=int, default=400_000); ap.add_argument("--cap", type=int, default=16384)
ap.add_argument("--index", default="/data/xgap/w252/dd-index.npz"); ap.add_argument("--inp", default="/data/xgap/w338/in"); ap.add_argument("--cand", default="/data/xgap/w338/cand")
a = ap.parse_args()
from transformers import AutoTokenizer
TK = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9
S_, E_, A_, NL_ = G.ids(TK)
IX = D.Index(a.index)
GW = np.load(f"{a.inp}/goldwin.npz")["vals"]
USED = json.load(open(f"{a.inp}/used-ids.json"))["xg"]
F314 = set()                                                       # every document of w314's three pools (oid = xgap / xcorp manifest id): never again
for _p in ("cx", "xc", "ood"):
    for _l in open(f"{a.inp}/f314-{_p}.manifest.jsonl"): F314.add(json.loads(_l)["oid"])
X = "/data/xgap/v1"
CAP = a.cap
ACC = collections.Counter(); REJ = collections.Counter()


def ids_of(text): return np.asarray(TK(text, add_special_tokens=False)["input_ids"], np.int64)


# ------------------------------------------------------------------ cutting to the cap
def cut_text(text, n_tokens, cap):
    """head of the text, ending at a paragraph break, <= cap tokens (and >= 60 % of cap when a break allows)"""
    cpt = len(text) / max(n_tokens, 1); tc = int(cap * cpt * 0.97)
    for _ in range(10):
        piece = text[:tc]
        e = piece.rfind("\n\n")
        if e > 0.6 * tc: piece = piece[:e]
        else:
            e = piece.rfind("\n")
            if e > 0.6 * tc: piece = piece[:e]
        piece = piece.rstrip("\n")
        n = len(ids_of(piece))
        if n <= cap: return piece, n
        tc = int(tc * 0.97 * cap / n)
    return None, 0


def cut_chat(prompt, cap):
    """the longest prefix ending at an assistant <|im_end|> (a user turn follows) with <= cap tokens"""
    ends = [m.end() for m in re.finditer(r"<\|im_end\|>\n(?=<\|im_start\|>user)", prompt)]
    if not ends: return None, 0
    lo, hi, best = 0, len(ends) - 1, None
    while lo <= hi:                                     # token count is monotone in the prefix length
        mid = (lo + hi) // 2; piece = prompt[:ends[mid]].rstrip("\n"); n = len(ids_of(piece))
        if n <= cap: best = (piece, n); lo = mid + 1
        else: hi = mid - 1
    return best if best else (None, 0)


def capped(prompt, kind):
    """-> (prompt, ids, cut: bool) or None"""
    ids = ids_of(prompt)
    if len(ids) <= CAP: return prompt, ids, False
    p, n = cut_chat(prompt, CAP) if kind == "chat" else cut_text(prompt, len(ids), CAP)
    if not p: REJ["cap-cut-failed"] += 1; return None
    return p, ids_of(p), True


# ------------------------------------------------------------------ dedup
def evaluate(ids, kind, indexed, check_gold):
    """text: every sampled window counts; chat: only windows ending in model-written tokens. ext = windows found in the dd252 index (calib + public + xcorp-v1 + xgap-v1 new; boilerplate = in >= 6 docs
    ignored); an INDEXED document is in the index itself, so it needs another document holding the window (count >= 2). gold = (h & 15) == 0 windows found in the token files of every golden /
    training set on box2. int = windows of documents already accepted into any pool. Rejected: text >= 10 % (or >= 40 windows) ext / int, gold >= 10 % or >= 8 windows; chat >= 30 %."""
    if kind == "chat":
        gen = G.doc_gen(ids, S_, E_, A_, NL_); w = D.windows(ids); pos = np.arange(len(w)) + D.K - 1; keep = gen[pos] == 1; w = w[keep]
    else: w = D.windows(ids)
    s = w[(w & np.uint64(3)) == 0]; n = len(s); fe = fi = fg = 0.0; he = hi = hg = 0
    if n:
        i = np.searchsorted(IX.vals, s); i[i >= len(IX.vals)] = 0
        found = (IX.vals[i] == s) & (IX.cnt[i] < D.BOILER) & (IX.cnt[i] >= (2 if indexed else 1)); he = int(found.sum()); fe = he / n
        hi = sum(1 for x in s.tolist() if 0 < ACC.get(x, 0) < 3); fi = hi / n
    if check_gold:
        g = w[(w & np.uint64(15)) == 0]
        if len(g):
            j = np.searchsorted(GW, g); j[j >= len(GW)] = 0; hg = int((GW[j] == g).sum()); fg = hg / len(g)
    lim = 0.3 if kind == "chat" else 0.10
    ok = not (fe >= lim or fi >= lim or (kind != "chat" and (he >= 40 or hi >= 40)) or fg >= 0.10 or hg >= 8)
    return ok, {"windows": n, "ext_hits": he, "ext_frac": round(fe, 4), "int_hits": hi, "gold_hits": hg, "gold_frac": round(fg, 4)}


def accept_windows(ids):
    for x in set(D.sampled(ids).tolist()): ACC[x] += 1


def gen_rows(ids): return int(G.doc_gen(ids, S_, E_, A_, NL_)[1:].sum())


def try_accept(rec, pool, indexed, check_gold, **extra):
    """rec: dict(id, source, category, kind, prompt, licence...) -> accepted doc dict or None"""
    r = capped(rec["prompt"], rec["kind"])
    if r is None: return None
    prompt, ids, cut = r
    if len(ids) < 32: REJ["short"] += 1; return None
    ok, info = evaluate(ids, rec["kind"], indexed, check_gold)
    if not ok: REJ["dup-" + pool] += 1; return None
    gr = gen_rows(ids)
    if gr < 16: REJ["few-gen-rows"] += 1; return None
    accept_windows(ids)
    return {"oid": rec["id"], "pool": pool, "source": rec["source"], "category": rec["category"], "cell": rec.get("cell") or rec["category"], "kind": rec["kind"], "tokens": len(ids), "tokens_orig": rec.get("tokens_orig", len(ids)),
            "cut": cut, "gen_rows": gr, "lic": rec.get("lic"), "lang": rec.get("lang"), "sha256": hashlib.sha256(prompt.encode()).hexdigest(), "dd": info, "prompt": prompt, **extra}


class RR:
    """round-robin over groups of records (seeded shuffles)"""
    def __init__(self, recs, key, seed):
        rng = random.Random(seed); self.g = collections.defaultdict(list)
        for c in recs: self.g[key(c)].append(c)
        for v in self.g.values(): rng.shuffle(v)
        self.keys = sorted(self.g); rng.shuffle(self.keys); self.k = 0

    def empty(self): return not any(self.g[k] for k in self.keys)

    def next(self):
        for _ in range(len(self.keys)):
            k = self.keys[self.k % len(self.keys)]; self.k += 1
            if self.g[k]: return self.g[k].pop()
        return None


# ------------------------------------------------------------------ manifest-backed pools
MAN = None; FILES = {}


def manifest():
    global MAN
    if MAN is None: MAN = [json.loads(l) for l in open(f"{X}/manifest.jsonl")]
    return MAN


def text_of(m):
    f = m["file"]
    if f not in FILES: FILES[f] = open(f"{X}/{f}", encoding="utf-8").read().split("\n")
    r = json.loads(FILES[f][m["line"]]); assert r["id"] == m["id"], (r["id"], m["id"]); return r["prompt"]


def rec_of(m, **kw): return {"id": m["id"], "source": m["source"], "category": m["category"], "cell": m.get("cell"), "kind": m["kind"], "prompt": text_of(m), "lic": m.get("licence") if isinstance(m.get("licence"), str) else json.dumps(m.get("licence")),
                             "tokens_orig": m["tokens"], "lang": m.get("lang"), **kw}


def build_cx():
    docs = []
    # -- xgap holdout part: never used
    fresh = [m for m in manifest() if m["origin"] == "xgap-v1" and m["holdout"] and m["id"] not in USED and m["id"] not in F314]
    CELLS = {"multilingual-text": 94, "multilingual-chat": 70, "code-langs": 52, "tools-other": 44, "long-docs": 36, "long-chat": 22}
    for cell, n in CELLS.items():
        pool = [m for m in fresh if m["cell"] == cell]
        if cell == "long-docs": pool.sort(key=lambda m: m["tokens"] > CAP)                      # whole documents first, windows after: both kinds are welcome, shuffle inside
        rr = RR(pool, lambda m: m["source"], a.seed * 31 + sum(map(ord, cell))); got = 0; fails = 0
        while got < n and not rr.empty():
            m = rr.next()
            if m is None: break
            d = try_accept(rec_of(m), "cx", True, True, part="xgap")
            if d: docs.append(d); got += 1
        print(f"cx xgap {cell}: {got}/{n} (pool {len(pool)}; sources {collections.Counter(d['source'] for d in docs if d['cell'] == cell).most_common(5)})", flush=True)
    return docs


def build_xc():
    Q = {"code": 54, "web": 40, "multilingual": 40, "tools": 28, "qa": 22, "chat": 32, "math": 22, "encyclopedic": 16, "books": 10, "reasoning": 18, "science": 8, "legal": 5, "agentic": 16, "long": 9}      # agentic: every xcorp agent session is also an xgap training doc (0 of 300 pass the golden-window check): quota kept so a rerun reports it, 0 expected
    xc = [m for m in manifest() if m["origin"] == "xcorp-v1" and "pisess" not in m["file"] and m["id"] not in F314]
    docs = []
    for cat, n in Q.items():
        pool = [m for m in xc if m["category"] == cat and 100 <= m["tokens"] and (cat not in ("agentic", "long") or True)]
        rr = RR(pool, lambda m: m["source"], a.seed * 17 + sum(map(ord, cat))); got = 0; tried = 0
        while got < n and not rr.empty() and tried < 40 * n:
            m = rr.next(); tried += 1
            if m is None: break
            d = try_accept(rec_of(m), "xc", True, True, part="xcorp")
            if d: docs.append(d); got += 1
        print(f"xc {cat}: {got}/{n} (tried {tried}, pool {len(pool)}; sources {collections.Counter(d['source'] for d in docs if d['category'] == cat).most_common(4)})", flush=True)
    return docs


# ------------------------------------------------------------------ halves + output
def halves(docs, tag):
    """stratified, deterministic split by document: strata = (category, token band); inside a stratum, documents ordered by sha256(salt + id) alternate A, B, B, A, ..."""
    st = collections.defaultdict(list)
    for d in docs: st[(d["category"], 0 if d["tokens"] < 1500 else 1 if d["tokens"] < 6000 else 2)].append(d)
    for k, v in sorted(st.items()):
        v.sort(key=lambda d: hashlib.sha256(f"338-half-{tag}:{d['oid']}".encode()).hexdigest())
        for i, d in enumerate(v): d["half"] = "AB"[(i + (hash_bit(tag, k)) ) % 2]


def hash_bit(tag, k): return int(hashlib.sha256(f"338-hb-{tag}:{k}".encode()).hexdigest(), 16) & 1


def write_set(tag, docs):
    od = f"{a.out}/{tag}/docs"; os.makedirs(od, exist_ok=True)
    docs = sorted(docs, key=lambda d: (-d["tokens"], d["oid"])); chunks = [[]]; acc = 0
    for i, d in enumerate(docs): d["xg_id"] = f"f338-{tag}-{i:04d}"
    for d in docs:
        if chunks[-1] and acc >= a.chunk_tokens: chunks.append([]); acc = 0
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
    for d in docs: c = cats[d["category"]]; c[0] += 1; c[1] += d["tokens"]; c[2] += d["gen_rows"]
    st = {"pool": tag, "docs": len(docs), "tokens": sum(d["tokens"] for d in docs), "gen_rows": sum(d["gen_rows"] for d in docs), "max_tokens": max(d["tokens"] for d in docs), "cut_docs": sum(d["cut"] for d in docs),
          "halves": {h: {"docs": sum(d["half"] == h for d in docs), "tokens": sum(d["tokens"] for d in docs if d["half"] == h), "gen_rows": sum(d["gen_rows"] for d in docs if d["half"] == h)} for h in "AB"},
          "categories": {k: {"docs": v[0], "tokens": v[1], "gen_rows": v[2]} for k, v in sorted(cats.items())}, "chunks": info}
    json.dump(st, open(f"{od}/xg-fin.stats.json", "w"), indent=1)
    with open(f"{a.out}/{tag}.manifest.jsonl", "w") as f:
        for d in docs: f.write(json.dumps({k: d[k] for k in d if k != "prompt"}, ensure_ascii=False) + "\n")
    json.dump({"A": [d["xg_id"] for d in docs if d["half"] == "A"], "B": [d["xg_id"] for d in docs if d["half"] == "B"]}, open(f"{a.out}/{tag}.halves.json", "w"))
    print(json.dumps({k: v for k, v in st.items() if k != "chunks"}, indent=1), flush=True)


if __name__ == "__main__":
    t0 = time.time(); only = a.pools.split(",")
    for tag, fn in (("cx", build_cx), ("xc", build_xc)):
        if tag not in only: continue
        docs = fn(); halves(docs, tag); write_set(tag, docs)
    print("rejections:", dict(REJ), f"({time.time() - t0:.0f}s)")
