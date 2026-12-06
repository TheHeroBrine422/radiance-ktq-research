#!/usr/bin/env python3
"""w296 greedycmp.py RESDIR A_GLOB_PART B_GLOB_PART -- greedy texts (greedy.py, res/TAG.greedy.json) of two builds' rows with the same
file / TP / DFlash2 setting: identical, or the first differing character of each prompt's text."""
import glob, json, os, sys
R, A, B = sys.argv[1:4]
for f in sorted(glob.glob(os.path.join(R, f"*{A}*.greedy.json"))):
    g = f.replace(A, B)
    if not os.path.exists(g): continue
    a, b = json.load(open(f)), json.load(open(g))
    out = []
    for x, y in zip(a, b):
        tx, ty = x.get("text", "") + x.get("reasoning", ""), y.get("text", "") + y.get("reasoning", "")
        if x == y: out.append("same")
        else:
            i = next((k for k in range(min(len(tx), len(ty))) if tx[k] != ty[k]), min(len(tx), len(ty)))
            out.append(f"diff@{i}/{len(tx)}")
    print(os.path.basename(f).replace(".greedy.json", ""), "->", os.path.basename(g).replace(".greedy.json", ""), ":", ", ".join(out))
