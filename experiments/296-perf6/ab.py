#!/usr/bin/env python3
"""w296 ab.py TAG BASE FIX [--shape S] [--json OUT] -- bench_twopass A/B from data/bench/TAG-NAME-K<rate>-r<round>.txt (BENCHDIR overrides
the dir): per rate, mode and M the ms a token (64 layers x the 48 GDN : 16 attention layer mean; a repeated M in a file: its last = the
steady state; median over rounds; pen.py's loader), FIX / BASE. One markdown table (rows = rates, columns = mode M), plus the base's ms."""
import json, sys
from pen import load

def main():
    a = sys.argv[1:]
    js = shape = None
    if "--json" in a:
        i = a.index("--json"); js = a[i + 1]; del a[i:i + 2]
    if "--shape" in a:
        i = a.index("--shape"); shape = a[i + 1]; del a[i:i + 2]
    tag, base, fix = a
    B, F = load(tag, base, shape), load(tag, fix, shape)
    cells = sorted({(md, M) for (md, M, k) in B}, key=lambda x: (x[0], x[1]))
    rates = sorted({k for (md, M, k) in B})
    out = {}
    print(f"## {tag}: {fix} / {base} ({shape or 'ms a token'}; base value in brackets)\n")
    print("| K | " + " | ".join(f"{md} M{M}" for md, M in cells) + " |")
    print("|---" * (1 + len(cells)) + "|")
    for k in rates:
        row = []
        for md, M in cells:
            b, f = B.get((md, M, k)), F.get((md, M, k))
            if b is None or f is None: row.append("-"); continue
            out[f"{k} {md} {M}"] = [b, f, f / b]
            row.append(f"{f / b:.3f} ({b:.2f})")
        print(f"| {k:g} | " + " | ".join(row) + " |")
    if js: json.dump(out, open(js, "w"), indent=1)

main()
