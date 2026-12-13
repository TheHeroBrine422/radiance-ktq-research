#!/usr/bin/env python3
"""mkjobs.py MAP214.json LAYERS ARMS OUT.txt -- one line per (arm n, tensor key, shipped K): "n key K" for the layers' trunk linears, smallest tensors first.
LAYERS "8,35,58"; ARMS "1,4,16"."""
import json, sys
m = json.load(open(sys.argv[1]))["weights"]; layers = [int(x) for x in sys.argv[2].split(",")]; arms = [int(x) for x in sys.argv[3].split(",")]
rows = []
for name, v in m.items():
    l = int(name.split(".")[1])
    if l not in layers: continue
    for k in v["keys"]:
        rows.append((v["rows"] // (2 if v["stacked"] else 1) * v["cols"], k, v["rate"]))
rows.sort()
with open(sys.argv[4], "w") as f:
    for size, k, K in rows:
        for n in arms: f.write(f"{n} {k} {K}\n")
print(len(rows), "tensors,", sum(r[0] for r in rows) / 1e6, "M weights per arm")
