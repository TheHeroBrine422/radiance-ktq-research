#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""gn1audit345.py OUT.json RUNDIR.. (w345 X0.5, box2 CPU) -- step-1 gradient-norm audit of FTR runs (w343's qad323 grad0-hook bug: on the on-card qad323 path the
first optimizer step's freed-tensor gradient was the running accumulator, logged gnorm ~5x the true one). Per run with a train.jsonl: gnorm at steps 1-3, the ratio
step1 / median(step2..5), the trainer (qad323 on-card if grad0.json exists and no host offload in run args), and a flag: ratio >= 2.5 -> 'bug-like'."""
import glob, json, os, sys
out = {}
for d in sys.argv[2:]:
    for tj in sorted(glob.glob(f"{d}/*/train.jsonl")) + sorted(glob.glob(f"{d}/train.jsonl")):
        r = os.path.dirname(tj); g = {}
        for l in open(tj):
            try: x = json.loads(l)
            except Exception: continue
            if x.get("what") == "main" and "gnorm" in x and x["step"] <= 6: g.setdefault(x["step"], x["gnorm"])
        if 1 not in g or len(g) < 3: continue
        rest = sorted(v for k, v in g.items() if k >= 2); med = rest[len(rest) // 2]
        host = any("host" in open(f).read() for f in glob.glob(f"{r}/*.json") + glob.glob(f"{r}/run.log")[:1] if os.path.getsize(f) < 5e6)
        out[r] = {"g1": g[1], "g2": g.get(2), "g3": g.get(3), "ratio1": g[1] / med if med else None, "grad0": os.path.exists(f"{r}/grad0.json"), "host_offload_mentioned": host,
                  "flag": "bug-like" if med and g[1] / med >= 2.5 else "ok"}
for k, v in out.items(): print(f"{v['flag']:9s} r1 {v['ratio1']:.2f} g1 {v['g1']:.4f} g2 {v['g2']:.4f} grad0 {int(v['grad0'])} host {int(v['host_offload_mentioned'])} {k}")
json.dump(out, open(sys.argv[1], "w"), indent=1)
