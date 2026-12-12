#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""selmon351.py OUTDIR --ledger LEDGER.jsonl --v31 v31-verify-split.json (w351 stage 2, box2 CPU) -- the train-side chat monitor:
50 multi-turn calib chats (20 WildChat, 15 smoltalk2, 15 tool chats; seeded 351), first 4,096 tokens, scored on the calib golden's official gen mask
(/data/q27/challenge/golden/calib, the bf16 reference: no new golden needed).

Candidates (RULES.md stage 2): calib docs of kind 'chat' from those sources whose pools214 pool is qad / fit / search (never verify, never train214 = the legacy
testbed's calib docs, so no monitor doc is trained in the grid), not in the V3.1 verify split, never listed in the ledger with role judge / final / check /
verify (w335's 26 P1 calib chats are allowed: qad / fit / search docs like the rest, trained only in w335's P1 arm, never in this testbed); >= 2 assistant turns (scored runs) and >= 200 scored rows within the first 4,096 tokens. Fill rule: a short stratum is filled
from WildChat, then smoltalk2. Writes OUTDIR/chatmon.json (doc indices, golden order = calib.jsonl order) and OUTDIR/chatmon-manifest.json (no text)."""
import argparse, json, os, collections
import numpy as np

CAL = "/data/q27/challenge"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--ledger", required=True); ap.add_argument("--v31", required=True)
ap.add_argument("--pools", default="/data/q27/w214/pools214.json"); ap.add_argument("--len", type=int, default=4096)
ap.add_argument("--seed", type=int, default=351); ap.add_argument("--n", default="wildchat:20,smoltalk:15,tool:15")
a = ap.parse_args()
TOOL = {"hermes-fc", "glaive-fc-v2", "when2call"}


def stratum(src):
    if src == "wildchat": return "wildchat"
    if src.startswith("smoltalk2/"): return "smoltalk"
    if src in TOOL: return "tool"
    return None


meta = [json.loads(l) for l in open(f"{CAL}/corpus/calib.jsonl")]
K = json.load(open(f"{CAL}/golden/calib/kld.json"))["docs"]; assert len(K) == len(meta)
gen = np.memmap(f"{CAL}/golden/calib/gen.u8", np.uint8, "r")
pool = json.load(open(a.pools))["pool"]; assert len(pool) == len(meta)
v31 = set(json.load(open(a.v31))["verify_v31"])
bad = set()
for l in open(a.ledger):
    r = json.loads(l)
    if isinstance(r["doc"], int) and r["role"] in ("judge", "final", "check", "verify"): bad.add(r["doc"])
cand = collections.defaultdict(list); why = collections.Counter()
for i, (m, d) in enumerate(zip(meta, K)):
    st = stratum(m["source"])
    if st is None or m["kind"] != "chat": continue
    if pool[i] not in ("qad", "fit", "search"): why["pool " + pool[i]] += 1; continue
    if i in v31: why["v31 verify"] += 1; continue
    if i in bad: why["ledger judge/final/check"] += 1; continue
    n = min(a.len, d["tokens"]); j0, j1 = d["score_from"], min(n, d["tokens"] - 1)
    if j1 <= j0: why["no rows"] += 1; continue
    g = np.asarray(gen[d["row0"]:d["row0"] + (j1 - j0)]).astype(bool)
    rows = int(g.sum()); turns = int(((np.diff(np.concatenate([[0], g.astype(np.int8)])) == 1)).sum())
    if turns < 2 or rows < 200: why["< 2 turns or < 200 rows in 4k"] += 1; continue
    cand[st].append({"i": i, "source": m["source"], "tokens": d["tokens"], "rows4k": rows, "turns4k": turns, "pool": pool[i]})
print("candidates:", {k: len(v) for k, v in cand.items()}, "excluded:", dict(why))
rng = np.random.default_rng(a.seed); pick = {}
for k in sorted(cand): rng.shuffle(cand[k])
want = {k: int(v) for k, v in (x.split(":") for x in a.n.split(","))}
for k, n in want.items(): pick[k] = cand[k][:n]
short = sum(want[k] - len(pick[k]) for k in want)
for k in ("wildchat", "smoltalk"):
    while short > 0 and len(cand[k]) > len(pick[k]): pick[k].append(cand[k][len(pick[k])]); short -= 1
docs = sorted(x["i"] for v in pick.values() for x in v)
os.makedirs(a.out, exist_ok=True)
json.dump(docs, open(f"{a.out}/chatmon.json", "w"))
man = {"golden": f"{CAL}/golden/calib", "len": a.len, "seed": a.seed, "docs": docs, "per_stratum": {k: len(v) for k, v in pick.items()},
       "rows4k": sum(x["rows4k"] for v in pick.values() for x in v), "candidates": {k: len(v) for k, v in cand.items()}, "excluded": dict(why),
       "items": sorted((x for v in pick.values() for x in v), key=lambda x: x["i"])}
json.dump(man, open(f"{a.out}/chatmon-manifest.json", "w"), indent=1)
print(f"{len(docs)} docs, {man['rows4k']} scored rows in their first {a.len} tokens: {man['per_stratum']}")
