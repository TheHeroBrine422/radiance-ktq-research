#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""clipdoc345.py OUT.json TRAIN.jsonl.. (w345 X0.6, box2 CPU) -- clip-doc events (qad220 --clip-doc 3: a segment whose gradient norm exceeds 3x the running median is
scaled down) per FTR run: total events, share of steps with >= 1 event, and a least-squares split of the per-step event count over the step's gen rows by corpus tag
(events per 100k rows of each tag). train.jsonl logs only the per-step count and the per-tag rows, so chat-ness is not separable here (the tags are corpora)."""
import json, sys
import numpy as np
out = {}
for f in sys.argv[2:]:
    R = [json.loads(l) for l in open(f) if '"what": "main"' in l]
    tags = sorted({t for r in R for t in r.get("n", {})}); y = np.array([r.get("clip_doc") or 0 for r in R], float)
    X = np.array([[r.get("n", {}).get(t, 0) / 1e5 for t in tags] for r in R])
    coef = np.linalg.lstsq(X, y, rcond=None)[0] if len(R) > len(tags) else [None] * len(tags)
    out[f] = {"steps": len(R), "events": int(y.sum()), "steps_with_event": round(float((y > 0).mean()), 3), "rows_by_tag": {t: int(X[:, k].sum() * 1e5) for k, t in enumerate(tags)},
              "events_per_100k_rows_by_tag": {t: round(float(c), 3) for t, c in zip(tags, coef)}, "first_quarter_events": int(y[:len(y) // 4].sum())}
    print(f, json.dumps(out[f]))
json.dump(out, open(sys.argv[1], "w"), indent=1)
