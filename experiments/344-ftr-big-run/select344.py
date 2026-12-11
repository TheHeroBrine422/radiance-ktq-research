#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""select344.py OUT.jsonl [--n 640] [--seed 344] (colo) -- w344: user-turn pool for the multi-turn training stratum.
Source: WildChat-4.8M multi-turn chats (dl344.py shards; ODC-BY). A chat keeps its first <= 10 user turns (>= 3). Its ORIGINAL rendering (original assistant turns, Qwen3.8 template, thinking off)
is checked with select335's evaluate(): windows ending in an assistant token (13-gram sampled windows) against dd252's index (calib + public + xcorp-v1 + xgap-v1, i.e. every training doc AND every judge doc
of those corpora, non-boilerplate) and against the golden windows (every tokens.i32 under /data/q27 at w338 time: F / F2 / LC / verify / public / training goldens); windows ending in a USER token are checked the same
way (the user turns are what we keep). Reject at the select335 thresholds (index >= 30 %, golden >= 10 % or >= 8 windows). The user turns of accepted chats count as accepted windows for later candidates.
Stratified by user turns kept: 3-4 : 35 %, 5-6 : 30 %, 7-10 : 35 % (the long-chat harm tracks assistant turns, #321), original rendering <= 24,576 tokens.
Output: one line per chat {id, hash, lang, users: [turn texts], orig_tokens, stratum, s_arm (True for ~half: also written by the 27B)}; no assistant text. Deterministic for a seed."""
import argparse, collections, glob, hashlib, json, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--n", type=int, default=640); ap.add_argument("--seed", type=int, default=344)
ap.add_argument("--index", default="/data/xgap/w252/dd-index.npz"); ap.add_argument("--gw", default="/data/xgap/w338/in/goldwin.npz"); ap.add_argument("--shards", default="/data/xgap/w344/in/wc/shard*.jsonl")
ap.add_argument("--max-orig", type=int, default=24576)
a = ap.parse_args()
sys.path.insert(0, "/data/xgap/w338/code"); sys.path.insert(0, "/data/xgap/code/xgap")
import dd252 as D
import genmask181 as G
import common as C
from transformers import AutoTokenizer
TK = AutoTokenizer.from_pretrained("/data/models/qwen38-27b-bf16"); TK.model_max_length = 10 ** 9
S_, E_, A_, NL_ = G.ids(TK)
IX = D.Index(a.index); GW = np.load(a.gw)["vals"]
ACC = collections.Counter(); REJ = collections.Counter()


def check(ids, gen_value):
    """overlap of the windows whose last token has gen mask == gen_value (1 = assistant text, 0 = user / template)"""
    gen = G.doc_gen(ids, S_, E_, A_, NL_); w = D.windows(ids); pos = np.arange(len(w)) + D.K - 1; w = w[gen[pos] == gen_value]
    s = w[(w & np.uint64(3)) == 0]; n = len(s); fe = fi = fg = 0.0; he = hi = hg = 0
    if n:
        i = np.searchsorted(IX.vals, s); i[i >= len(IX.vals)] = 0
        found = (IX.vals[i] == s) & (IX.cnt[i] < D.BOILER) & (IX.cnt[i] >= 1); he = int(found.sum()); fe = he / n
        hi = sum(1 for x in s.tolist() if 0 < ACC.get(x, 0) < 3); fi = hi / n
    g = w[(w & np.uint64(15)) == 0]
    if len(g):
        j = np.searchsorted(GW, g); j[j >= len(GW)] = 0; hg = int((GW[j] == g).sum()); fg = hg / len(g)
    ok = not (fe >= 0.3 or fi >= 0.3 or fg >= 0.10 or hg >= 8)
    return ok, {"windows": n, "ext_hits": he, "ext_frac": round(fe, 4), "int_hits": hi, "gold_hits": hg, "gold_frac": round(fg, 4)}


def stratum(k): return "t3-4" if k <= 4 else "t5-6" if k <= 6 else "t7-10"


def main():
    rng = random.Random(a.seed); cands = []
    for f in sorted(glob.glob(a.shards)):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); k = min(len(r["msgs"]) // 2, 10)
            r["msgs"] = r["msgs"][:2 * k]; r["k"] = k; cands.append(r)
    rng.shuffle(cands)
    quota = {"t3-4": int(a.n * 0.35), "t5-6": int(a.n * 0.30), "t7-10": a.n - int(a.n * 0.35) - int(a.n * 0.30)}
    got = collections.defaultdict(list); seen = set()
    print("candidates", len(cands), collections.Counter(stratum(c["k"]) for c in cands), flush=True)
    for r in cands:
        st = stratum(r["k"])
        if len(got[st]) >= quota[st] or r["hash"] in seen: continue
        if "<|im_" in "".join(m["content"] for m in r["msgs"]): REJ["template-tokens"] += 1; continue
        prompt, think = C.render_chat(r["msgs"])
        if think != "off": REJ["think-on"] += 1; continue
        ids = np.asarray(TK(prompt, add_special_tokens=False)["input_ids"], np.int64)
        if len(ids) > a.max_orig: REJ["too-long"] += 1; continue
        ok1, i1 = check(ids, 1); ok0, i0 = check(ids, 0)
        if not (ok1 and ok0): REJ["dup-asst" if not ok1 else "dup-user"] += 1; continue
        for x in set(D.sampled(ids).tolist()): ACC[x] += 1
        seen.add(r["hash"])
        got[st].append({"hash": r["hash"], "lang": r["lang"], "users": [m["content"] for m in r["msgs"] if m["role"] == "user"], "orig_tokens": int(len(ids)), "stratum": st, "dd_asst": i1, "dd_user": i0})
        if all(len(got[s]) >= quota[s] for s in quota): break
    print("rejections", dict(REJ), "got", {k: len(v) for k, v in got.items()}, flush=True)
    docs = [d for s in ("t3-4", "t5-6", "t7-10") for d in got[s]]
    docs.sort(key=lambda d: hashlib.sha256(f"344:{d['hash']}".encode()).hexdigest())
    for i, d in enumerate(docs):
        d["id"] = f"w344-mt-{i:04d}"
        d["s_arm"] = bool(int(hashlib.sha256(f"344s:{d['hash']}".encode()).hexdigest(), 16) % 2)     # ~half of every stratum also gets 27B-written turns
    with open(a.out + ".part", "w") as f:
        for d in docs: f.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.replace(a.out + ".part", a.out)
    print(len(docs), "chats", sum(d["s_arm"] for d in docs), "with an S arm; user tokens (orig render) total", sum(d["orig_tokens"] for d in docs))


main()
