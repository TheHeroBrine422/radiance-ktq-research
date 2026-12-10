#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""halfidx316.py POOL... (w316, box2, no GPU) -- the document indices of half A of w314's fresh pools in their goldens' kld.json order: /data/q27/w316/halves/<POOL>A.json (a JSON list).
Half B is never indexed here (it is held for later). The pool's meta jsonl (w314 select314: one line per document in golden order, `half` A / B, `tokens`) is checked against the golden's
kld.json (document count and every token count) before anything is written."""
import json, os, sys
for pool in sys.argv[1:]:
    meta = [json.loads(l) for l in open(f"/data/q27/w314/{pool}/docs/xg-fin.jsonl.meta.jsonl")]
    g = json.load(open(f"/data/q27/pools314/{pool}/golden/kld.json"))["docs"]
    assert len(g) == len(meta), (pool, len(g), len(meta))
    bad = [i for i in range(len(g)) if g[i]["tokens"] != meta[i]["tokens"]]
    assert not bad, (pool, "token counts differ at", bad[:5])
    a = [i for i, m in enumerate(meta) if m["half"] == "A"]
    os.makedirs("/data/q27/w316/halves", exist_ok=True)
    json.dump(a, open(f"/data/q27/w316/halves/{pool}A.json.part", "w")); os.replace(f"/data/q27/w316/halves/{pool}A.json.part", f"/data/q27/w316/halves/{pool}A.json")
    print(pool, "half A:", len(a), "of", len(g), "documents", sum(meta[i]["gen_rows"] for i in a), "gen rows (meta)")
