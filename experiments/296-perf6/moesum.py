#!/usr/bin/env python3
"""w296 moesum.py TAG NAME [--col gu|dn|pair] [--json F] -- test_moe --bench outputs data/bench/TAG-NAME-K*-r*.txt: per shape and token count
the column's us (unchained, min of the bench's reps; median of rounds) at each rate, with the excess over the integer mix (pen.py's rule)."""
import glob, json, math, os, re, statistics, sys
a = sys.argv[1:]; col = "pair"; js = None
if "--col" in a: i = a.index("--col"); col = a[i + 1]; del a[i:i + 2]
if "--json" in a: i = a.index("--json"); js = a[i + 1]; del a[i:i + 2]
tag, name = a[0], a[1]; ci = {"gu": 3, "dn": 4, "pair": 5}[col]
D = {}
for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bench", f"{tag}-{name}-K*-r*.txt")):
    k = float(re.search(r"-K([0-9.]+)-r", f).group(1)); sh = None
    for line in open(f):
        m = re.match(r"^(\S.*?) \| gu K", line)
        if m: sh = m.group(1).split(" (")[0]; continue
        s = line.split()
        if sh and len(s) > 6 and s[0].isdigit() and s[3] == "|":
            D.setdefault((sh, int(s[0]), k), []).append(float(s[ci + 1]))
D = {key: statistics.median(v) for key, v in D.items()}
cells = sorted({(sh, M) for sh, M, k in D}); rates = sorted({k for sh, M, k in D}); out = {}
print(f"## {tag} {name} {col} us (excess over the integer mix, %)\n")
print("| K | " + " | ".join(f"{sh[:10]} M{M}" for sh, M in cells) + " |"); print("|---" * (1 + len(cells)) + "|")
for k in rates:
    row = []
    for sh, M in cells:
        v = D.get((sh, M, k)); lo, hi = math.floor(k), math.ceil(k); pen = None
        if v is None: row.append("-"); continue
        if lo != hi and (sh, M, float(lo)) in D and (sh, M, float(hi)) in D:
            f = k - lo; pen = v / ((1 - f) * D[(sh, M, float(lo))] + f * D[(sh, M, float(hi))]) - 1
        out.setdefault(f"{sh} M{M}", {})[str(k)] = {"v": v, "pen": pen}
        row.append(f"{v:.1f}" + (f" ({100 * pen:+.1f})" if pen is not None else ""))
    print(f"| {k:g} | " + " | ".join(row) + " |")
if js: json.dump({"tag": tag, "name": name, "col": col, "cells": out}, open(js, "w"), indent=1, sort_keys=True)
