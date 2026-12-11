#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""chk345.py PLAN.json MONITOR.json OUT (w345, CPU) -- qad345's data path without a card: parse the trainer flags run345.py passes, run build_data
(--plan231 + --fe-docs + --fixed-eval 0) and print the plan's steps / rows / monitor size, so a pair job is not spent on a data error."""
import os, sys, types
sys.argv[0:1] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "qad345.py")]
plan, mon, out = sys.argv[1:4]
import importlib.util
sp = importlib.util.spec_from_file_location("qad345", sys.argv[0]); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
Q = m.Q; IN = "/data/q27/w214"; LV = f"{IN}/lv/2.50"; os.makedirs(out, exist_ok=True)
a = Q.parser().parse_args([out, "--model", "/data/q27/models/qwen38-27b-bf16", "--level", f"{LV}/trunk", "--chunks", f"@{IN}/chunks214.txt", "--calib", "/data/q27/challenge/golden/calib",
    "--pools", f"{IN}/pools214.json", "--pool", "train214", "--genmask", f"{IN}/genmask", "--Q", "8192", "--V", "2", "--budgets", "2e6", "--seed", "1001",
    "--fixed-eval", "0", "--fe-docs", mon, "--fe-every", "25", "--cap", "262144", "--plan231", plan, "--lr", "2.5e-4", "--decay-frac", "0.2"])
d = types.SimpleNamespace(rank=0, world=1, local=0, barrier=lambda: None, allsum=lambda x: x)
P = m.build_data(a, d, lambda s, *_: print(s, flush=True))
print("CHECK OK: items", len(P["C"].items), "steps", len(P["steps"]), "last", P["last"], "rows to last", int(P["cum"][P["last"] - 1]), "monitor", len(P["fe"]))
