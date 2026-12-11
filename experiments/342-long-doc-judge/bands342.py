#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""bands342.py NAME=PERDOC.json ... (VM) -- w342: mean scored KL per position band (context length of the predicted token) and per cell from rad2perdoc342.py's `bands`, row-weighted; ratio of the 2nd arm to the 1st per band."""
import json, sys
arms = [a.split("=", 1) for a in sys.argv[1:]]; D = {n: json.load(open(p))["bands"] for n, p in arms}
names = ["0-8k", "8-16k", "16-32k", "32-64k", "64-128k", "128k+"]; cells = sorted({k.split("|")[0] for k in D[arms[0][0]]} - {"all"}) + ["all"]
for n, _ in arms:
    print(f"\n#### {n}: mean scored KL by context length (rows in k)\n\n| cell | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for c in cells: print(f"| {c} | " + " | ".join(f"{D[n][f'{c}|{b}'][1] / D[n][f'{c}|{b}'][0]:.4f} ({D[n][f'{c}|{b}'][0] / 1000:.0f}k)" if f"{c}|{b}" in D[n] else "-" for b in names) + " |")
if len(arms) > 1:
    a, b = arms[0][0], arms[1][0]
    print(f"\n#### ratio of means {b} / {a} by context length\n\n| cell | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for c in cells: print(f"| {c} | " + " | ".join(f"{(D[b][f'{c}|{x}'][1] / D[b][f'{c}|{x}'][0]) / (D[a][f'{c}|{x}'][1] / D[a][f'{c}|{x}'][0]):.3f}" if f"{c}|{x}" in D[a] and f"{c}|{x}" in D[b] else "-" for x in names) + " |")
