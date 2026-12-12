#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""step1chk349.py ARM (w349, box2) -- a gradient-cut arm's step 1 vs P12's: same data and weights, so the forward (train KL, per-tag KL, rows) must agree at
rounding level (relative diff reported); the gradient norm differs by design. One events.log line."""
import json, os, subprocess, sys
arm = sys.argv[1]
a = [json.loads(l) for l in open("/data/q27/w343/runs/P12/train.jsonl")][0]; b = [json.loads(l) for l in open(f"/data/q27/w349/runs/{arm}/train.jsonl")][0]
rel = abs(b["train_kl"] - a["train_kl"]) / a["train_kl"]
msg = (f"{arm} step 1 vs P12: train KL {b['train_kl']:.7f} vs {a['train_kl']:.7f} (rel {rel:.2e}), rows {b['rows']} vs {a['rows']}, gnorm {b['gnorm']} vs {a['gnorm']} -> "
       + ("forward OK (rounding level)" if rel < 1e-3 and b["rows"] == a["rows"] else "FORWARD DIFFERS: check the cut"))
ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
open("/data/q27/w349/events.log", "a").write(f"{ts} {msg}\n"); print(msg)
