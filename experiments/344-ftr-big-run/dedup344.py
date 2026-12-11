#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""dedup344.py OUT.json NAME=GOLDEN_DIR[@IDS.json] ... (box2, CPU, run niced) -- w344: 13-gram overlap audit of the TRAINING corpus of the big FTR run against every judge we read, all windows (not a sample), counting SCORED
windows (window's last token is a scored position of the candidate's gen mask: assistant tokens of chats, every token of plain documents; chat-template / system / tool-schema preambles shared by many chats are not evidence).
Reference groups (tokens of the goldens, all under /data/q27): F-CX / F-XC / F-OOD (w314, pools314), F2-CX / F2-XC (w338, pools338), LC (w335, pools335/lc), LD (w342, any path with pools342 / ld), public (golden/public*),
verify (the calib golden's documents of pools-v3 'verify' = calib-ids344.json["verify"]; the V1.1 verify_v31 docs are inside it). A candidate document is FLAGGED at >= 10 % of its scored windows (or >= 40 windows) in one group.
NAME=DIR[@ids.json]: a candidate golden (tokens.i32 + kld.json + gen.u8 or ext genmask; `calib` ids = a list of document indices). Writes OUT.json (per group: docs flagged, max fraction, worst docs) and prints a summary.
Sampling-free; the same hash as dd252 / dedupcheck338 (K = 13)."""
import json, os, sys, time
import numpy as np

K = 13; P = np.uint64(0x9E3779B97F4A7C15); Q = "/data/q27"


def windows(t):
    n = len(t)
    if n < K: return np.zeros(0, np.uint64)
    t = np.asarray(t).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        acc = np.zeros(n - K + 1, np.uint64)
        for k in range(K): acc = acc * P + t[k:n - K + 1 + k]
        acc ^= acc >> np.uint64(29); acc = acc * np.uint64(0xBF58476D1CE4E5B9); acc ^= acc >> np.uint64(32)
    return acc


def hits(S, w):
    if len(S) == 0 or len(w) == 0: return 0
    j = np.searchsorted(S, w); j[j >= len(S)] = 0; return int((S[j] == w).sum())


def doc_arrays(d, ids=None, genfile=None):
    m = json.load(open(f"{d}/kld.json")); tok = np.memmap(f"{d}/tokens.i32", np.int32, "r")
    gen = np.fromfile(genfile or f"{d}/gen.u8", np.uint8); off = 0; out = []
    for i, dd in enumerate(m["docs"]):
        n = dd["tokens"]
        if ids is None or i in ids:
            t = np.asarray(tok[off:off + n]); w = windows(t); sc = np.zeros(n, np.uint8); sf = int(dd.get("score_from", 0)); sc[sf + 1:] = gen[dd["row0"]:dd["row0"] + n - 1 - sf]      # rows start at score_from (a teacher cut: only the generated turn has rows)
            out.append((i, n, w, w[sc[K - 1:] == 1], dd.get("source")))
        off += n
    return out


args = sys.argv[1:]; outp = args[0]; cands = {}
for a in args[1:]:
    name, rest = a.split("=", 1); d, _, ids = rest.partition("@"); cands[name] = (d, set(json.load(open(ids))) if ids else None)
verify = set(json.load(open(f"{Q}/w344/in/calib-ids344.json"))["verify"])
ext_mask = {"xg-fin": f"{Q}/queue/ext/genmask/xg-fin.u8"}             # tset1 / tset2: their own gen.u8 (all ones) + score_from
GROUPS = {"F-CX(w314)": ["/pools314/cx/"], "F-XC(w314)": ["/pools314/xc/"], "F-OOD(w314)": ["/pools314/ood/"], "F2-CX(w338)": ["/pools338/cx/"], "F2-XC(w338)": ["/pools338/xc/"], "LC(w335)": ["/pools335/lc/"],
          "LD(w342)": ["/pools342", "/ld/"], "public": ["/golden/public"]}
files = {g: [] for g in GROUPS}
for root, ds, fs in os.walk(Q):
    ds[:] = [x for x in ds if x not in ("venv", "models", "L", "levels309", "levels", "arms", "teach230", "w230", "w232", "queue")]
    if "tokens.i32" in fs and os.path.getsize(os.path.join(root, "tokens.i32")) > 100000:
        p = os.path.join(root, "tokens.i32") if root.endswith("/") else os.path.join(root, "tokens.i32")
        for g, keys in GROUPS.items():
            if any(k in p for k in keys) and "/golden/calib" not in p: files[g].append(p)
t0 = time.time(); SETS = {}
for g, fl in files.items():
    if not fl: print(f"{g}: no golden found (pending?)", flush=True); continue
    parts = []
    for p in fl:
        m = np.memmap(p, np.int32, "r")
        for a in range(0, len(m), 8_000_000): parts.append(np.unique(windows(np.asarray(m[a:a + 8_000_000 + K - 1]))))
    SETS[g] = np.unique(np.concatenate(parts)); print(f"{g}: {len(fl)} files, {len(SETS[g])} windows ({time.time() - t0:.0f}s)", flush=True)
SETS["verify(calib)"] = np.unique(np.concatenate([x[2] for x in doc_arrays(f"{Q}/challenge/golden/calib", verify)])); print("verify(calib):", len(SETS["verify(calib)"]), flush=True)
res = {"groups": {g: int(len(s)) for g, s in SETS.items()}, "candidates": {}}
for name, (d, ids) in cands.items():
    docs = doc_arrays(d, ids, ext_mask.get(os.path.basename(d.rstrip("/")))); rows = []
    for i, n, w, ws, src in docs:
        r = {"doc": i, "tokens": n, "windows_scored": int(len(ws)), "src": src}
        for g, S in SETS.items(): r[g] = hits(S, ws)
        rows.append(r)
    s = {}
    for g in SETS:
        h = np.array([r[g] for r in rows]); f = np.array([r[g] / max(r["windows_scored"], 1) for r in rows]); flag = (f >= 0.10) | (h >= 40)
        s[g] = {"docs": len(rows), "docs_any_hit": int((h > 0).sum()), "docs_flagged": int(flag.sum()), "max_frac": round(float(f.max()), 4) if len(f) else 0.0, "max_hits": int(h.max()) if len(h) else 0,
                "docs_frac_ge_50pct": int((f >= 0.5).sum()), "flagged_by_source": dict(__import__("collections").Counter(rows[j]["src"] for j in np.nonzero(flag)[0]).most_common(8)),
                "flagged_docs": [rows[j]["doc"] for j in np.nonzero(flag)[0][:50]]}
    res["candidates"][name] = {"summary": s, "rows": rows}
    print(name, f"{len(rows)} docs", {g: (v["docs_flagged"], v["docs_frac_ge_50pct"], v["max_frac"]) for g, v in s.items()}, flush=True)
json.dump(res, open(outp + ".part", "w")); os.replace(outp + ".part", outp)
