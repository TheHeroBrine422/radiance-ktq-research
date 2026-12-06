#!/usr/bin/env python3
"""w296 moeab.py TAG BASE FIX -- test_moe --bench A/B from data/bench/TAG-NAME-K<rate>-r<round>.txt: per shape, rate and token count the
unchained gate_up / down / pair us (median over rounds), FIX / BASE."""
import glob, os, re, statistics, sys
def load(tag, name):
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bench"); out = {}
    for f in glob.glob(os.path.join(d, f"{tag}-{name}-K*-r*.txt")):
        k = re.search(r"-K([0-9.]+)-r\d+\.txt$", f).group(1); sh = None
        for l in open(f):
            if " | gu K" in l: sh = l.split(" | ")[0].strip().replace(" (K4.0)", "")
            m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", l)
            if m and sh: out.setdefault((sh, float(k), int(m[1])), []).append((float(m[4]), float(m[5]), float(m[6])))
    return {key: [statistics.median(x[i] for x in v) for i in range(3)] for key, v in out.items()}
tag, b, f = sys.argv[1:4]
B, F = load(tag, b), load(tag, f)
print(f"## {tag}: {f} / {b} (gate_up, down, pair; base pair us)\n\n| shape | K | tokens | gu | dn | pair | base pair us |\n|---|---|---|---|---|---|---|")
for key in sorted(B):
    if key not in F: continue
    x, y = B[key], F[key]
    print(f"| {key[0]} | {key[1]:g} | {key[2]} | {y[0]/x[0]:.3f} | {y[1]/x[1]:.3f} | {y[2]/x[2]:.3f} | {x[2]:.1f} |")
