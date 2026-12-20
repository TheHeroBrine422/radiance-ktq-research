#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""slices437.py KLD_JSON GEN_U8 OUTDIR [--rows 200000] (w437, INDEX #423) -- the two KL slices of the 27B encode-lottery study, from the calib golden
(`challenge/golden/calib`: kld.json + gen.u8, document i = calib document i = pools-v3.json pool[i]).

Rules (AGENTS data rules, eval-data.md): calib fit + search pool only (one pool since 11-13), whole documents (no cut), the agent traces left out
(ripgrep / cobra are 100k+ token sessions; the read runs one card), documents <= 16,384 tokens (selection by length, no truncation) with >= 32
scored rows (gen mask), least-used first: a document's 27B-line decision count = sum of `decisions` over its ledger lines whose role decides
(select / check / fit / monitor / final / judge / report-only) on a 27B line (v3, v3.1, v3-head, v4, all); statistics (fit-hessian / fit-diag) and
training lines do not count (training on these docs does not bias a PTQ level's KL read).  Least-used documents are shuffled (seed 437) and dealt
alternately to FIT (selection: per-block best-of-N, bisection) and HELD (judging only) until each has --rows scored rows.
Writes OUTDIR/fit437.json, held437.json (document index lists for qad323 --eval-sets NAME=GOLDEN@DOCS), manifest437.json, ledger-lines437.jsonl."""
import argparse, json, os, random
import numpy as np

LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "corpora", "pools", "ledger.jsonl")
POOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "corpora", "pools", "pools-v3.json")
DECIDING = {"select", "check", "fit", "monitor", "final", "judge", "report-only"}
LINES27 = {"v3", "v3.1", "v3-head", "v4", "all"}
MAX_TOK, MIN_ROWS = 16384, 32


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kld"); ap.add_argument("gen"); ap.add_argument("out"); ap.add_argument("--rows", type=int, default=200000)
    a = ap.parse_args()
    kld = json.load(open(a.kld)); docs = kld["docs"]; gen = np.fromfile(a.gen, np.uint8); assert gen.size == kld["rows"]
    pv = json.load(open(POOLS)); pool = pv["pool"]; assert len(pool) == len(docs)
    used = np.zeros(len(docs))
    for l in open(LEDGER):
        r = json.loads(l)
        if r.get("role") in DECIDING and any(x in LINES27 for x in str(r.get("line", "")).split(",")) and r.get("decisions"):
            used[r["doc"]] += r["decisions"]
    cand = []
    for i, d in enumerate(docs):
        if pool[i] not in ("fit", "search") or d["source"].startswith("agent-trace") or d["tokens"] > MAX_TOK: continue
        sc = int(gen[d["row0"]: d["row0"] + d["tokens"] - 1].sum())
        if sc < MIN_ROWS: continue
        cand.append((used[i], i, sc))
    rng = random.Random(437)
    levels = sorted({u for u, _, _ in cand})
    order = []
    for u in levels:                                   # least-used first, shuffled within a usage level
        grp = [c for c in cand if c[0] == u]; rng.shuffle(grp); order += grp
    sl = {"fit437": [], "held437": []}; rows = {"fit437": 0, "held437": 0}; turn = 0
    for u, i, sc in order:
        if min(rows.values()) >= a.rows: break
        name = ("fit437", "held437")[turn % 2]
        if rows[name] >= a.rows: name = "held437" if name == "fit437" else "fit437"
        sl[name].append(i); rows[name] += sc; turn += 1
    os.makedirs(a.out, exist_ok=True)
    man = {"golden": "challenge/golden/calib", "rules": __doc__.split("Rules")[1].split("Writes")[0].strip(), "candidates": len(cand), "slices": {}}
    for name, idx in sl.items():
        idx = sorted(idx)
        json.dump(idx, open(f"{a.out}/{name}.json", "w"))
        src = {}
        for i in idx: src[docs[i]["source"]] = src.get(docs[i]["source"], 0) + 1
        man["slices"][name] = {"docs": len(idx), "scored_rows": rows[name], "tokens": int(sum(docs[i]["tokens"] for i in idx)),
                               "max_prior_decisions": float(max(used[i] for i in idx)), "pools": {p: sum(pool[i] == p for i in idx) for p in ("fit", "search")}, "sources": src}
    json.dump(man, open(f"{a.out}/manifest437.json", "w"), indent=1)
    note = {"fit437": "w437 (INDEX #423): FIT KL slice of the 27B encode-lottery study (whole docs <= 16k, least-used fit+search docs); per-block best-of-N sign picks and layer-swap bisection are judged on it (many reads, tens of decisions)",
            "held437": "w437 (INDEX #423): HELD-OUT KL slice of the 27B encode-lottery study (whole docs <= 16k, least-used fit+search docs, disjoint from fit437); read once per finished arm (whole-model seeds, the assembled best-of-N level), never selected on"}
    with open(f"{a.out}/ledger-lines437.jsonl", "w") as f:
        for name, idx in sl.items():
            for i in sorted(idx):
                f.write(json.dumps({"doc": i, "use": f"w437-{name[:-3]}", "role": "select" if name == "fit437" else "check", "line": "v3", "decisions": 30 if name == "fit437" else 6,
                                    "from": 0, "to": docs[i]["tokens"], "date": "2026-12-19", "note": note[name]}) + "\n")
    print(json.dumps(man["slices"], indent=1))


if __name__ == "__main__":
    main()
