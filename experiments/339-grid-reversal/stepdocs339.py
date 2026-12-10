#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""stepdocs339.py OUT.json SEED STEP[,STEP..] (w339, box2 CPU) -- rebuild a w326 round's data plan without training (qad220's build_data with the grid's data args and order seed
SEED; plancheck335's approach) and list, per requested optimizer step, the calib documents it trains on (golden doc index, token span, scored rows) plus the other corpora's
item counts. Used to name the docs behind round 2's step-11 calib spike (seed 1001)."""
import json, os, sys, types
sys.path.insert(0, "/data/q27/w323/code/experiments/323-break-queue")
import qad323 as M
Q = M.Q
out, seed, want = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
IN = "/data/q27/w214"; tmp = f"/data/q27/w339/plan-{seed}"; os.makedirs(tmp, exist_ok=True)
args = [tmp, "--level", "/x", "--model", "/data/q27/models/qwen38-27b-bf16", "--chunks", f"@{IN}/chunks214.txt", "--calib", "/data/q27/challenge/golden/calib", "--pools", f"{IN}/pools214.json",
        "--pool", "train214", "--genmask", f"{IN}/genmask", "--budgets", "2e6", "--V", "12", "--Q", "1024", "--lr", "1e-4", "--warmup", "8", "--decay-shape", "cosine-all",
        "--seed", seed, "--fixed-eval", "20000", "--fe-every", "25", "--clip-gnorm", "3", "--clip-doc", "3"]
a = Q.parser().parse_args(args)
d = types.SimpleNamespace(rank=0, world=1, barrier=lambda: None, local=0)
P = Q.build_data(a, d, lambda s, *x: print(s[:300], flush=True))
C, steps = P["C"], P["steps"]
res = {}
for s in want:
    st = steps[s - 1]; rec = {"calib": [], "other": {}}
    for segs in st:
        for it, sa, sb in segs:
            gi, i = C.items[it][0], C.items[it][1]; name = C.tags[gi]
            if name == "calib": rec["calib"].append({"doc": int(i), "a": int(sa), "b": int(sb), "doc_tokens": int(C.items[it][2])})
            else: rec["other"][name] = rec["other"].get(name, 0) + 1
    res[s] = rec; print("step", s, json.dumps(rec)[:1500], flush=True)
json.dump(res, open(out, "w"), indent=1)
