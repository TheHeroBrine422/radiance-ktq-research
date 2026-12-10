#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""halfidx338.py (box2) -- w338: write the reads' document-index lists of the A halves, /data/q27/pools314b/f2cxA.json and f2xcA.json (indices in the recorded golden's document order = corpus.meta.jsonl order of
/data/q27/pools338/{cx,xc}/golden), from /data/q27/w338/{cx,xc}.halves.json (xg_id lists). Only A lists are written: half B is for the final verification and is never read in this project phase (no B index file exists).
Checks: golden docs == pool docs, every A id found once, A and B disjoint, token counts equal the manifest's."""
import json, os
Q = "/data/q27"; os.makedirs(f"{Q}/pools314b", exist_ok=True)
for p in ("cx", "xc"):
    meta = [json.loads(l) for l in open(f"{Q}/pools338/{p}/golden/corpus.meta.jsonl")]; pos = {m["xg_id"]: i for i, m in enumerate(meta)}
    assert len(pos) == len(meta)
    H = json.load(open(f"{Q}/w338/{p}.halves.json")); man = {json.loads(l)["xg_id"]: json.loads(l) for l in open(f"{Q}/w338/{p}.manifest.jsonl")}
    assert set(H["A"]) | set(H["B"]) == set(pos) and not set(H["A"]) & set(H["B"]), p
    kd = json.load(open(f"{Q}/pools338/{p}/golden/kld.json"))["docs"]
    assert all(kd[pos[x]]["tokens"] == man[x]["tokens"] for x in pos), "token count mismatch"
    A = sorted(pos[x] for x in H["A"]); json.dump(A, open(f"{Q}/pools314b/f2{p}A.json.part", "w")); os.replace(f"{Q}/pools314b/f2{p}A.json.part", f"{Q}/pools314b/f2{p}A.json")
    print(p, len(meta), "docs, A", len(A), "docs, gen rows A", sum(man[x]["gen_rows"] for x in H["A"]))
