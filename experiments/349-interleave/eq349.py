#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""eq349.py (w349, box2) -- flags off = P12 check: runs/EQ (qad349, P12's command + --max-steps 3) vs P12's train.jsonl / fixed.jsonl: train KL, per-tag KL, gradient
norm, rows bitwise on every common step, and the step-0 fixed eval -> /data/q27/w349/ana/eq.json + one events.log line."""
import json, os, subprocess
W = "/data/q27/w349"; P12 = "/data/q27/w343/runs/P12"; EQ = f"{W}/runs/EQ"


def rd(p): return [json.loads(l) for l in open(p) if l.strip()]


a = {r["step"]: r for r in rd(f"{P12}/train.jsonl") if r["what"] == "main"}; b = {r["step"]: r for r in rd(f"{EQ}/train.jsonl") if r["what"] == "main"}
keys = ("rows", "train_kl", "by", "n", "gnorm", "clip_doc", "clip", "lr")
steps = sorted(set(a) & set(b)); diff = {s: {k: (a[s].get(k), b[s].get(k)) for k in keys if a[s].get(k) != b[s].get(k)} for s in steps}
fa = [r for r in rd(f"{P12}/fixed.jsonl") if r["step"] == 0][0]; fb = [r for r in rd(f"{EQ}/fixed.jsonl") if r["step"] == 0][0]
ok = bool(steps) and not any(diff.values()) and fa["sums"] == fb["sums"]
rec = {"steps": steps, "bitwise": ok, "diff": {str(s): v for s, v in diff.items() if v}, "fixed0_equal": fa["sums"] == fb["sums"], "fixed0": [fa["kl"], fb["kl"]]}
json.dump(rec, open(f"{W}/ana/eq.json", "w"), indent=1)
ts = subprocess.run(["date", "+%m-%d %I:%M %p %Z"], capture_output=True, text=True, env=dict(os.environ, TZ="America/Chicago")).stdout.strip()
msg = f"EQ (flags off vs P12, steps {steps}): {'BITWISE' if ok else 'DIFFERS: ' + json.dumps(rec['diff'])[:400]}; fixed eval step 0 equal {rec['fixed0_equal']}"
open(f"{W}/events.log", "a").write(f"{ts} {msg}\n"); print(msg)
