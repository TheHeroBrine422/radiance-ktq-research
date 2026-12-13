#!/usr/bin/env python3
"""gpu_table.py TIMES.jsonl -- bench355 times as min–max ratio to mad (same run) over the shapes, per bench and K."""
import sys, json, collections
R = [json.loads(l) for l in open(sys.argv[1])]
MAD = "v=1;i=0;A=d0474b;B=2545f491;o=-;o=-;o=-;t=bs;M=3f3f3f3f"
mad = {(r["bench"], r["K"], r["shape"]): r["us"] for r in R if r["spec"] == MAD}
def name(s):
    if s == MAD: return "mad"
    if "t=lut" in s: return f"V{s[2]} LUT b{[x for x in s.split(';') if x.startswith('b=')][0][2:]}"
    if "w=" in s: w = [x for x in s.split(";") if x.startswith("w=")][0][2:].split(":"); return f"V{s[2]} W{w[0]} {w[1]} {'perm' if 't=perm' in s else 'bs'}"
    return f"V{s[2]} one-word"
tab = collections.defaultdict(dict)
for r in R: k = (r["bench"], r["K"], r["shape"]); tab[name(r["spec"])][k] = r["us"] / mad[k]
Ks = sorted(set(k for _, k, _ in mad)); benches = [b for b in ("c1", "c8", "moe", "prefill") if any(x[0] == b for x in mad)]
print("| code | " + " | ".join(f"{b} K{K:g}" for b in benches for K in Ks) + " |"); print("|---|" + "---|" * (len(benches) * len(Ks)))
for n, d in tab.items():
    cells = []
    for b in benches:
        for K in Ks:
            v = [x for (bb, KK, sh), x in d.items() if bb == b and KK == K]
            cells.append(f"{min(v):.2f}–{max(v):.2f}" if v else "–")
    print(f"| {n} | " + " | ".join(cells) + " |")
print("\nmad µs: " + ", ".join(f"{b} K{K:g} {sh} {u:.0f}" for (b, K, sh), u in sorted(mad.items())))
