#!/usr/bin/env python3
"""w296 pen.py TAG NAME [--shape S] [--json F] -- fractional-K penalty from data/bench/TAG-NAME-K*-r*.txt: per mode and M, the ms a token
(64 layers x the 48 GDN : 16 attention layer mean, median of rounds, a repeated M in a file its last; --shape S: that shape's us instead; --shape layer: the layer from the shapes, for --dims runs) at each rate, and at each
fractional rate K its excess over the linear mix of its integer neighbours floor(K) / ceil(K) (bytes scale with K); sub-1 rates
(K < 1) are given against K1 itself."""
import glob, json, math, os, re, statistics, sys

def load(tag, name, shape=None):
    d = os.environ.get("BENCHDIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "bench")
    lay, sh = {}, {}
    for f in sorted(glob.glob(os.path.join(d, f"{tag}-{name}-K*-r*.txt"))):
        m = re.match(rf"{re.escape(tag)}-{re.escape(name)}-K([0-9.]+)-r(\d+)\.txt$", os.path.basename(f))
        if not m: continue
        k = float(m.group(1))
        fsh, flay = {}, {}   # this file's values; a repeated M (a warm-up prefix, --m 16,16,1,..) keeps its last
        for line in open(f):
            s = line.split()
            if len(s) >= 9 and s[1].isdigit() and s[8] == "y":
                fsh[(s[4], int(s[3]), s[0], k)] = float(s[5])
            lm = re.match(r"layer M\s+(\d+) (\S+)\s*: GDN\s+([0-9.]+) us, attention\s+([0-9.]+) us, mean .*?([0-9.]+) us", line)
            if lm: flay[(lm.group(2), int(lm.group(1)), k)] = float(lm.group(5)) * 64 / 1000
        for key, v in fsh.items(): sh.setdefault(key, []).append(v)
        for key, v in flay.items(): lay.setdefault(key, []).append(v)
    if shape == "layer":   # --dims runs: the 48 GDN : 16 attention layer from the shapes, ms a token
        G = ["gdn_qkv", "gdn_z", "ssm_out", "gate_up", "down"]; A = ["attn_qg", "attn_k", "attn_v", "attn_o", "gate_up", "down"]
        med = {key: statistics.median(v) for key, v in sh.items()}
        out = {}
        for (md, M, s, k) in med:
            if s != "gate_up": continue
            try:
                g = sum(med[(md, M, x, k)] for x in G); a = sum(med[(md, M, x, k)] for x in A)
            except KeyError: continue
            out[(md, M, k)] = (48 * g + 16 * a) / 64 * 64 / 1000
        return out
    if shape:
        return {(md, M, k): statistics.median(v) for (md, M, s, k), v in sh.items() if s == shape}
    return {key: statistics.median(v) for key, v in lay.items()}

def main():
    a = sys.argv[1:]
    shape = js = None
    if "--shape" in a: i = a.index("--shape"); shape = a[i + 1]; del a[i:i + 2]
    if "--json" in a: i = a.index("--json"); js = a[i + 1]; del a[i:i + 2]
    tag, name = a[0], a[1]
    D = load(tag, name, shape)
    cells = sorted({(md, M) for md, M, k in D})
    rates = sorted({k for md, M, k in D})
    out = {}
    print(f"## {tag} {name} {shape or 'layer ms a token'}: value (excess over the integer mix, %)\n")
    print("| K | " + " | ".join(f"{md} M{M}" for md, M in cells) + " |")
    print("|---" * (1 + len(cells)) + "|")
    for k in rates:
        row = []
        for md, M in cells:
            v = D.get((md, M, k))
            if v is None: row.append("-"); continue
            lo, hi = math.floor(k), math.ceil(k)
            pen = None
            if k < 1 and (md, M, 1.0) in D: pen = v / D[(md, M, 1.0)] - 1
            elif lo != hi and (md, M, float(lo)) in D and (md, M, float(hi)) in D:
                f = k - lo
                pen = v / ((1 - f) * D[(md, M, float(lo))] + f * D[(md, M, float(hi))]) - 1
            out.setdefault(f"{md}{M}", {})[str(k)] = {"v": v, "pen": pen}
            row.append(f"{v:.3f}" + (f" ({100 * pen:+.1f})" if pen is not None else ""))
        print(f"| {k:g} | " + " | ".join(row) + " |")
    if js: json.dump({"tag": tag, "name": name, "shape": shape, "cells": out}, open(js, "w"), indent=1, sort_keys=True)

if __name__ == "__main__":
    main()
