#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""dedupcheck342.py POOL... (box2) -- w342: independent 13-gram overlap audit of the recorded LD, stronger than select342's gate (ALL windows, not a 1/16 sample; plain + chat documents alike).
A window counts as SCORED when its last token is a scored position of the golden's gen mask (a plain document: every window; a chat document: windows ending in assistant-written tokens): the chat template / system prompt /
tool-schema preambles shared by many chats are not evidence of a duplicate (w342 first run: counting all windows flagged 30-60 documents per pool through such boilerplate); both counts are reported, the flag uses the scored one.
For each reference group (every tokens.i32 under /data/q27 beside a kld.json, grouped by name: F-CX / F-XC / F-OOD (w314), the LC panel (w335), calib, public, ...) the sets of all 13-gram window hashes
(dd252 / goldwin hash) are built; each document of the F2 pool (/data/q27/pools342/POOL/golden/tokens.i32 + kld.json) reports the fraction of its windows found per group. Also the two LD against each other.
Windows that occur in >= 6 documents of the pool itself (chat preambles, licence headers, tool schemas) are not removed here: a document is flagged at >= 10 % of its windows (or >= 40 windows) in one group.
Writes /data/q27/pools342/dedupcheck.json and prints a summary. CPU only; run niced."""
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


pools = sys.argv[1:]; Q = "/data/q27"; mine = {f"{Q}/pools342/{p}/golden/tokens.i32" for p in pools}
files = []
for root, ds, fs in os.walk(Q):
    ds[:] = [d for d in ds if d not in ("venv", "models", "L", "levels309", "levels", "arms")]
    if "tokens.i32" in fs and os.path.getsize(os.path.join(root, "tokens.i32")) > 100000: files.append(os.path.join(root, "tokens.i32"))


def group(p):
    if p in mine or "/w342/" in p: return None            # the LD golden itself and its chunk recordings under /data/q27/w342/ld/rec (the same tokens)
    for tag, key in (("F-CX(w314)", "/pools314/cx/"), ("F-XC(w314)", "/pools314/xc/"), ("F-OOD(w314)", "/pools314/ood/"), ("LC(w335)", "/pools335/lc/"), ("F2-CX(w338)", "/pools338/cx/"), ("F2-XC(w338)", "/pools338/xc/"), ("calib", "/golden/calib/"),
                     ("public", "/golden/public"), ("train-mix(xc8k/tr32k/tset)", "xc8k"), ("train-mix(xc8k/tr32k/tset)", "tr32k"), ("train-mix(xc8k/tr32k/tset)", "tset")):
        if key in p: return tag
    return "other-goldens"


G = {}
for p in sorted(files):
    g = group(p)
    if g: G.setdefault(g, []).append(p)
res = {"groups": {g: len(v) for g, v in G.items()}, "pools": {}}; t0 = time.time(); SETS = {}
for g, v in sorted(G.items()): SETS[g] = uniq_windows(v); print(f"{g}: {len(v)} files, {len(SETS[g])} unique windows ({time.time() - t0:.0f}s)", flush=True)


def hits(S, w):
    j = np.searchsorted(S, w); j[j >= len(S)] = 0; return int((S[j] == w).sum())


own = {}; load = {}
for pool in pools:
    d = f"{Q}/pools342/{pool}/golden"; m = json.load(open(f"{d}/kld.json")); tok = np.memmap(f"{d}/tokens.i32", np.int32, "r"); meta = [json.loads(l) for l in open(f"{d}/corpus.meta.jsonl")]
    gen = np.fromfile(f"{d}/gen.u8", np.uint8); off = 0; docs = []
    for i, dd in enumerate(m["docs"]):
        t = np.asarray(tok[off:off + dd["tokens"]]); off += dd["tokens"]; w = windows(t)
        scored = np.zeros(dd["tokens"], np.uint8); scored[1:] = gen[dd["row0"]:dd["row0"] + dd["tokens"] - 1]; ws = scored[K - 1:] == 1          # window i ends at token i + K - 1
        docs.append((meta[i].get("xg_id"), dd["tokens"], np.unique(w), np.unique(w[ws])))
    load[pool] = docs; own[pool] = np.unique(np.concatenate([x[2] for x in docs]))
for pool in pools:
    rows = []
    for i, (xid, n, wa, wsc) in enumerate(load[pool]):
        r = {"doc": i, "xg_id": xid, "tokens": n, "windows_all": len(wa), "windows_scored": len(wsc)}
        for g, S in SETS.items(): r[g] = [hits(S, wa), hits(S, wsc)]
        for other in pools:
            if other != pool: r[f"LD({other})"] = [hits(own[other], wa), hits(own[other], wsc)]
        rows.append(r)
    res["pools"][pool] = rows
summary = {}
for pool, rows in res["pools"].items():
    s = {}
    for g in [k for k in rows[0] if k not in ("doc", "xg_id", "tokens", "windows_all", "windows_scored")]:
        hs = np.array([r[g][1] for r in rows]); ha = np.array([r[g][0] for r in rows]); fs = np.array([r[g][1] / max(r["windows_scored"], 1) for r in rows]); fa = np.array([r[g][0] / max(r["windows_all"], 1) for r in rows])
        s[g] = {"scored": {"docs_any_hit": int((hs > 0).sum()), "docs_ge10_windows": int((hs >= 10).sum()), "docs_ge40_windows": int((hs >= 40).sum()), "docs_frac_ge_10pct": int((fs >= 0.10).sum()), "max_frac": round(float(fs.max()), 4),
                           "max_hits": int(hs.max()), "worst_docs": [rows[i]["xg_id"] for i in np.argsort(-fs)[:3]]},
                "all": {"docs_any_hit": int((ha > 0).sum()), "docs_frac_ge_10pct": int((fa >= 0.10).sum()), "max_frac": round(float(fa.max()), 4)}}
    summary[pool] = s
res["summary"] = summary
json.dump(res, open(f"{Q}/pools342/dedupcheck.json.part", "w")); os.replace(f"{Q}/pools342/dedupcheck.json.part", f"{Q}/pools342/dedupcheck.json")
for pool, s in summary.items():
    print(pool)
    for g, v in s.items():
        x = v["scored"]; y = v["all"]
        print(f"  {g:28s} SCORED windows: any {x['docs_any_hit']:4d} >=10w {x['docs_ge10_windows']:4d} >=40w {x['docs_ge40_windows']:4d} >=10% {x['docs_frac_ge_10pct']:3d} max {x['max_frac']:.3f} ({x['max_hits']}) {x['worst_docs'][:2]}"
              f" | ALL windows: any {y['docs_any_hit']:4d} >=10% {y['docs_frac_ge_10pct']:3d} max {y['max_frac']:.3f}")
