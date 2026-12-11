#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""halfidx342.py (box2) -- w342: write the read list of LD half A, /data/q27/pools342/ldA.json (document indices in the recorded golden's order = corpus.meta.jsonl order of /data/q27/pools342/ld/golden),
from /data/q27/w342/ld.halves.json (xg_id lists). Only the A list is written: half B is for the final verification and is never read in this project phase (no B index file exists).
Checks: golden docs == pool docs, every id found once, A and B disjoint, token counts equal the manifest's."""
import json, os
Q = "/data/q27"
meta = [json.loads(l) for l in open(f"{Q}/pools342/ld/golden/corpus.meta.jsonl")]; pos = {m["xg_id"]: i for i, m in enumerate(meta)}
assert len(pos) == len(meta)
H = json.load(open(f"{Q}/w342/ld.halves.json")); man = {json.loads(l)["xg_id"]: json.loads(l) for l in open(f"{Q}/w342/ld.manifest.jsonl")}
assert set(H["A"]) | set(H["B"]) == set(pos) and not set(H["A"]) & set(H["B"])
kd = json.load(open(f"{Q}/pools342/ld/golden/kld.json"))["docs"]
assert all(kd[pos[x]]["tokens"] == man[x]["tokens"] for x in pos), "token count mismatch"
A = sorted(pos[x] for x in H["A"]); json.dump(A, open(f"{Q}/pools342/ldA.json.part", "w")); os.replace(f"{Q}/pools342/ldA.json.part", f"{Q}/pools342/ldA.json")
print("ld", len(meta), "docs, A", len(A), "docs, scored rows A", sum(man[x]["gen_rows"] for x in H["A"]))
