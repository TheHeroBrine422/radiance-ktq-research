#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""spikedocs345.py PLAN.json MONITOR.json RUNDIR (w345, box2 CPU) -- the documents of the spike-skipped steps of a qad345 run: rebuilds the trainer's plan (chk345's
flags) and prints, for every step in RUNDIR/spike.jsonl with skip=true (logged step k = plan step k - 1) and every step whose train KL > 3x the run median, each
stream's segments (golden, doc, tokens a..b, source of the doc from its corpus meta when present)."""
import json, os, sys, types, importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
plan, mon, run = sys.argv[1:4]
sys.argv = [os.path.join(HERE, "qad345.py")]
sp = importlib.util.spec_from_file_location("qad345", sys.argv[0]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
Q = m.Q; IN = "/data/q27/w214"; out = "/tmp/spikedocs345"; os.makedirs(out, exist_ok=True)
a = Q.parser().parse_args([out, "--model", "/data/q27/models/qwen38-27b-bf16", "--level", f"{IN}/lv/2.50/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", "/data/q27/challenge/golden/calib",
    "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--Q", "8192", "--V", "2", "--budgets", "2e6", "--seed", "1001",
    "--fixed-eval", "0", "--fe-docs", mon, "--fe-every", "25", "--cap", "262144", "--plan231", plan, "--lr", "1e-4"])
d = types.SimpleNamespace(rank=0, world=1, local=0, barrier=lambda: None, allsum=lambda x: x)
P = m.build_data(a, d, lambda s, *_: None); C, steps = P["C"], P["steps"]
S = [json.loads(l) for l in open(f"{run}/spike.jsonl")]; T = [json.loads(l) for l in open(f"{run}/train.jsonl") if '"main"' in l]
med = float(np.median([t["train_kl"] for t in T]))
want = sorted({s["step"] for s in S if s["skip"]} | {t["step"] for t in T if t["train_kl"] > 3 * med})
meta = {}
for k in want:
    tag = "SKIP" if any(s["step"] == k and s["skip"] for s in S) else "high"
    print(f"step {k} ({tag}; train KL {next((t['train_kl'] for t in T if t['step'] == k), None)}):")
    for sid, segs in enumerate(steps[k - 1]):
        for it, sa, sb in segs:
            gi, i, n = C.items[it][:3]; g = C.g[gi]
            if g.d not in meta:
                f = os.path.join(g.d, "corpus.meta.jsonl"); meta[g.d] = [json.loads(l) for l in open(f)] if os.path.exists(f) else None
            src = meta[g.d][i].get("source") if meta[g.d] and i < len(meta[g.d]) else "?"
            print(f"  stream {sid}: {g.name}:{i} tokens {sa}-{sb} of {n} ({src})")
