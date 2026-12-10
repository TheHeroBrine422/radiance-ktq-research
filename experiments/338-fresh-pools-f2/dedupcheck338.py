#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""dedupcheck338.py POOL... (box2) -- w338: independent 13-gram overlap audit of the recorded F2 pools, stronger than select338's gate (ALL windows, not a 1/16 sample; plain + chat documents alike).
For each reference group (every tokens.i32 under /data/q27 beside a kld.json, grouped by name: F-CX / F-XC / F-OOD (w314), the LC panel (w335), calib, public, ...) the sets of all 13-gram window hashes
(dd252 / goldwin hash) are built; each document of the F2 pool (/data/q27/pools338/POOL/golden/tokens.i32 + kld.json) reports the fraction of its windows found per group. Also the two F2 pools against each other.
Windows that occur in >= 6 documents of the pool itself (chat preambles, licence headers, tool schemas) are not removed here: a document is flagged at >= 10 % of its windows (or >= 40 windows) in one group.
Writes /data/q27/pools338/dedupcheck.json and prints a summary. CPU only; run niced."""
import json, os, sys, time
import numpy as np
K = 13; P = np.uint64(0x9E3779B97F4A7C15)


def windows(t):
    n = len(t)
    if n < K: return np.zeros(0, np.uint64)
    t = np.asarray(t).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        acc = np.zeros(n - K + 1, np.uint64)
        for k in range(K): acc = acc * P + t[k:n - K + 1 + k]
        acc ^= acc >> np.uint64(29); acc = acc * np.uint64(0xBF58476D1CE4E5B9); acc ^= acc >> np.uint64(32)
    return acc


def uniq_windows(paths):
    out = []
    for p in paths:
        m = np.memmap(p, np.int32, "r")
        for a in range(0, len(m), 8_000_000): out.append(np.unique(windows(np.asarray(m[a:a + 8_000_000 + K - 1]))))
    return np.unique(np.concatenate(out))


pools = sys.argv[1:]; Q = "/data/q27"; mine = {f"{Q}/pools338/{p}/golden/tokens.i32" for p in pools}
files = []
for root, ds, fs in os.walk(Q):
    ds[:] = [d for d in ds if d not in ("venv", "models", "L", "levels309", "levels", "arms")]
    if "tokens.i32" in fs and os.path.getsize(os.path.join(root, "tokens.i32")) > 100000: files.append(os.path.join(root, "tokens.i32"))


def group(p):
    if p in mine: return None
    for tag, key in (("F-CX(w314)", "/pools314/cx/"), ("F-XC(w314)", "/pools314/xc/"), ("F-OOD(w314)", "/pools314/ood/"), ("LC(w335)", "/pools335/lc/"), ("calib", "/golden/calib/"),
                     ("public", "/golden/public"), ("train-mix(xc8k/tr32k/tset)", "xc8k"), ("train-mix(xc8k/tr32k/tset)", "tr32k"), ("train-mix(xc8k/tr32k/tset)", "tset")):
        if key in p: return tag
    return "other-goldens"


G = {}
for p in sorted(files):
    g = group(p)
    if g: G.setdefault(g, []).append(p)
res = {"groups": {g: len(v) for g, v in G.items()}, "pools": {}}; t0 = time.time(); SETS = {}
for g, v in sorted(G.items()): SETS[g] = uniq_windows(v); print(f"{g}: {len(v)} files, {len(SETS[g])} unique windows ({time.time() - t0:.0f}s)", flush=True)
other = {}
for pool in pools:
    d = f"{Q}/pools338/{pool}/golden"; m = json.load(open(f"{d}/kld.json")); tok = np.memmap(f"{d}/tokens.i32", np.int32, "r"); meta = [json.loads(l) for l in open(f"{d}/corpus.meta.jsonl")]
    off = 0; rows = []
    for i, dd in enumerate(m["docs"]):
        w = np.unique(windows(np.asarray(tok[off:off + dd["tokens"]]))); off += dd["tokens"]; r = {"doc": i, "xg_id": meta[i].get("xg_id"), "tokens": dd["tokens"], "windows": len(w)}
        for g, S in SETS.items():
            j = np.searchsorted(S, w); j[j >= len(S)] = 0; h = int((S[j] == w).sum()); r[g] = h
        rows.append(r)
    other[pool] = np.unique(np.concatenate([windows(np.asarray(tok[:]))]))
    res["pools"][pool] = rows
if len(pools) == 2:                                                       # F2-CX vs F2-XC, per document (windows of the other pool)
    for pool, oth in ((pools[0], pools[1]), (pools[1], pools[0])):
        d = f"{Q}/pools338/{pool}/golden"; m = json.load(open(f"{d}/kld.json")); tok = np.memmap(f"{d}/tokens.i32", np.int32, "r"); S = other[oth]; off = 0
        for r, dd in zip(res["pools"][pool], m["docs"]):
            w = np.unique(windows(np.asarray(tok[off:off + dd["tokens"]]))); off += dd["tokens"]; j = np.searchsorted(S, w); j[j >= len(S)] = 0; r[f"other-F2({oth})"] = int((S[j] == w).sum())
summary = {}
for pool, rows in res["pools"].items():
    s = {}
    for g in list(SETS) + [k for k in rows[0] if k.startswith("other-F2")]:
        fr = np.array([r[g] / max(r["windows"], 1) for r in rows]); hits = np.array([r[g] for r in rows])
        s[g] = {"docs_any_hit": int((hits > 0).sum()), "docs_ge10_windows": int((hits >= 10).sum()), "docs_ge40_windows": int((hits >= 40).sum()), "docs_frac_ge_10pct": int((fr >= 0.10).sum()),
                "max_frac": round(float(fr.max()), 4), "max_hits": int(hits.max()), "total_hits": int(hits.sum()), "total_windows": int(sum(r["windows"] for r in rows)),
                "worst_docs": [rows[i]["xg_id"] for i in np.argsort(-fr)[:3]]}
    summary[pool] = s
res["summary"] = summary
json.dump(res, open(f"{Q}/pools338/dedupcheck.json.part", "w")); os.replace(f"{Q}/pools338/dedupcheck.json.part", f"{Q}/pools338/dedupcheck.json")
for pool, s in summary.items():
    print(pool)
    for g, v in s.items(): print(f"  {g:32s} any {v['docs_any_hit']:4d}  >=10w {v['docs_ge10_windows']:4d}  >=40w {v['docs_ge40_windows']:4d}  >=10% {v['docs_frac_ge_10pct']:3d}  max frac {v['max_frac']:.3f} (hits {v['max_hits']})  worst {v['worst_docs']}")
