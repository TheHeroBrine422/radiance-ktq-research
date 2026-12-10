#!/usr/bin/env python3
"""plancheck335.py (box2, CPU) -- w335: build the data plan of a P1 arm WITHOUT training (qad335's build_data with --lc-docs) and of the base arm (without), compare: the base order is the
same, the LC items are spread, rows / shares. Usage: plancheck335.py OUTDIR LC_DOCS.json [--copies 2]"""
import json, os, sys, types, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qad335 as M
Q = M.Q; D = M.D
out, lcd = sys.argv[1], sys.argv[2]; copies = int(sys.argv[sys.argv.index("--copies") + 1]) if "--copies" in sys.argv else 2
IN = "/data/q27/w214"; os.makedirs(out, exist_ok=True)
base = ["x", out, "--level", "/x", "--model", "/data/q27/models/qwen38-27b-bf16", "--chunks", f"@{IN}/chunks214.txt", "--calib", "/data/q27/challenge/golden/calib", "--pools", f"{IN}/pools214.json", "--pool", "train214",
        "--genmask", f"{IN}/genmask", "--budgets", "2e6", "--V", "12", "--Q", "1024", "--lr", "1e-4", "--warmup", "8", "--decay-shape", "cosine-all", "--seed", "1000", "--fixed-eval", "20000", "--clip-gnorm", "3"]
res = {}
for tag, extra in (("base", []), ("lc", ["--lc-docs", lcd, "--lc-copies", str(copies)])):
    sys.argv = base[:1] + base[1:] + extra
    a = Q.parser().parse_args(base[1:] + extra); M.DONE[0] = False
    d = types.SimpleNamespace(rank=0, world=1, barrier=lambda: None)
    P = Q.build_data(a, d, lambda s, *x: print(tag, s[:300]))
    C, steps = P["C"], P["steps"]
    seen = {}
    for st in steps:
        for segs in st:
            for it, aa, bb in segs: seen[it] = seen.get(it, 0) + 1
    rows_tr = sum(C.items[it][3] for it in seen)            # rows of every item touched (an item cut by the budget end counts whole)
    res[tag] = {"items": len(C.items), "steps": len(steps), "cum_last": int(P["cum"][-1]), "last": int(P["last"]), "touched_items": len(seen)}
    n_base = 1857 if False else None
    print(tag, res[tag], flush=True)
json.dump(res, open(f"{out}/plancheck.json", "w"), indent=1)
