#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkslice475.py OUT REGISTRY.json (box2, CPU; w475, INDEX #461): the slices of AUTO's coarse stage on the 27B, rows copied from bf16 goldens, gen.u8 = the corrected mask.
JUDGE: 400 general texts of w464's kl464B (first 4,096 tokens), drawn first.  FIT: 400 others (first 1,024 tokens; the tool keeps a quarter of them out of every fit).  A FIT document that shares >= 10 % of its 12-token shingles with a JUDGE document is left out.
TOOLS: pack own-tools-judge1 whole + 40 of own-agent-judge1's 100 documents (different sessions first), whole documents."""
import collections, json, os, sys
import numpy as np
O, REG = sys.argv[1:3]; CAL = "/data/q27/challenge/golden/calib"; EXT = "/hero/q27/queue/ext/gold/"; SH = 12


class Gold:
    def __init__(s, d): s.d = d; s.m = json.load(open(d + "/kld.json")); s.docs = s.m["docs"]; s.off = np.concatenate([[0], np.cumsum([x["tokens"] for x in s.docs])]); s.t = np.memmap(d + "/tokens.i32", np.int32, "r"); s.g = np.memmap(d + "/gen.u8.model", np.uint8, "r"); s.top = np.memmap(d + "/top.bin", np.uint8, "r").reshape(-1, 8 * 512); s.r = np.memmap(d + "/rows.f32", np.float32, "r").reshape(-1, 3); assert s.m["top"] == 512 and len(s.top) == len(s.r) == len(s.g) == s.m["rows"]


def shingles(t):
    t = t.astype(np.uint64); p = np.uint64(1099511628211); h = np.zeros(max(1, len(t) - SH + 1), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(SH): h = h * p + (t[j:len(t) - SH + 1 + j] + np.uint64(1469598103))
    return set(h.tolist())


def write(name, D):
    o = f"{O}/{name}"; os.makedirs(o, exist_ok=True); row = 0; M = []; F = {f: open(f"{o}/{f}", "wb") for f in ("tokens.i32", "top.bin", "rows.f32", "gen.u8")}
    for g, i, cut, meta in D:
        d = g.docs[i]; n = min(d["tokens"], cut); sf = d["score_from"]; a = d["row0"]; b = a + n - 1 - sf; w = np.array(g.g[a:b])
        F["tokens.i32"].write(np.asarray(g.t[g.off[i]:g.off[i] + n]).astype("<i4").tobytes()); F["top.bin"].write(np.asarray(g.top[a:b]).tobytes()); F["rows.f32"].write(np.asarray(g.r[a:b]).tobytes()); F["gen.u8"].write(w.tobytes())
        M.append({"source": d["source"], "tokens": n, "score_from": sf, "row0": row, **meta, "from": [os.path.relpath(g.d, "/"), i], "scored": int(w.sum())}); row += b - a
    [f.close() for f in F.values()]; json.dump({"format": "radiance-kld-top-1", "model": "Qwen/Qwen3.8-27B", "corpus": "", "n_vocab": 248320, "top": 512, "rows": row, "docs": M}, open(o + "/kld.json.part", "w")); os.replace(o + "/kld.json.part", o + "/kld.json")
    print(name, len(M), "docs", sum(m["tokens"] for m in M), "tokens", sum(m["scored"] for m in M), "scored", dict(collections.Counter(m["category"] for m in M)), flush=True); return M


c = Gold(CAL); rows = [json.loads(l) for l in open("/data/q27/challenge/corpus/calib.jsonl")]; assert len(rows) == len(c.docs); cat = [r["category"] for r in rows]; K = [int(i) for i in json.load(open("/hero/q27/w464/data/kl464B.json"))]
T = [i for i in K if cat[i] not in ("tools", "agentic") and int(np.asarray(c.g[c.docs[i]["row0"]:c.docs[i]["row0"] + min(1024, c.docs[i]["tokens"]) - 1]).sum()) >= 32]; rng = np.random.default_rng(4750); T = [int(x) for x in rng.permutation(T)]
tok = lambda i: np.asarray(c.t[c.off[i]:c.off[i + 1]]); J, rest = T[:400], T[400:]; js = collections.Counter(h for i in J for h in shingles(tok(i))); boiler = {h for h, n in js.items() if n > 20}; js = set(js) - boiler; drop = [i for i in rest if (lambda s: len(s & js) / max(1, len(s)))(shingles(tok(i))) >= 0.1]; F = [i for i in rest if i not in set(drop)][:400]
print(len(K), "kl464B documents,", len(T), "general texts usable, left out of FIT as near-copies", len(drop)); assert len(F) == 400 and not set(F) & set(J)
a = write("JUDGE", [(c, i, 4096, {"group": "text", "category": cat[i]}) for i in J]); b = write("FIT", [(c, i, 1024, {"group": "text", "category": cat[i]}) for i in F])
P = json.load(open(REG))["packs"]; A = P["own-agent-judge1"]["docs"]; seen, first, later = set(), [], []
for k in np.random.default_rng(4751).permutation(len(A)): d = A[k]; (later if d["session"] in seen else first).append(d); seen.add(d["session"])
g = {t: Gold(EXT + t) for t in ("tset1", "tset2")}; t = write("TOOLS", [(g[d["golden"]], d["i"], 10 ** 9, {"group": n, "category": n, "id": d["id"], "session": d["session"]}) for n, L in (("own-tools", P["own-tools-judge1"]["docs"]), ("own-agent", (first + later)[:40])) for d in L])
for n, L in (("own-tools", P["own-tools-judge1"]["docs"]), ("own-agent", (first + later)[:40])):
    for d, m in zip(L, [m for m in t if m["group"] == n]): assert d["tokens"] == m["tokens"], (d["id"], d["tokens"], m["tokens"])
json.dump({"seed": 4750, "judge": J, "fit": F, "near_copies": drop, "tools": [m["id"] for m in t], "judge_tokens": [m["tokens"] for m in a], "fit_tokens": [m["tokens"] for m in b]}, open(O + "/manifest.json", "w")); print("sessions of the agent turns", len({m["session"] for m in t if m["group"] == "own-agent"}))
