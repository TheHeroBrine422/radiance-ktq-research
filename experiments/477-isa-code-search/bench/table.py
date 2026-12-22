#!/usr/bin/env python3
"""table.py DIR OUT.tsv: cycles an instruction. alone = one wave (independent / dependent = latency), full = 8 waves on the SIMD (issue slots), wave32 and wave64"""
import json, sys, collections
D = collections.defaultdict(dict)
for w in (32, 64):
    k = json.load(open(f"{sys.argv[1]}/k{w}.json"))
    for l in open(f"{sys.argv[1]}/r{w}.txt"):
        i, a, f, n = l.split(); name, div, ln = k[int(i)]; b, v = name.rsplit(':', 1) if name[0] == 'V' else (name, 'ind'); D[b][w, v] = (float(a) / div, float(f) / div, ln / div)
g = lambda r, k, i: f"{r[k][i]:.2f}" if k in r else "-"
with open(sys.argv[2], 'w') as o:
    o.write("form\tw32_slots\tw32_latency\tw32_lit_alone\tw32_lit_slots\tw32_samebank_alone\tw32_ind_alone\tw64_slots\tw64_latency\tw64_ind_alone\n")
    for b in sorted(D): r = D[b]; o.write('\t'.join([b, g(r, (32, 'ind'), 1), g(r, (32, 'dep'), 0), g(r, (32, 'lit'), 0), g(r, (32, 'lit'), 1), g(r, (32, 'sb'), 0), g(r, (32, 'ind'), 0), g(r, (64, 'ind'), 1), g(r, (64, 'dep'), 0), g(r, (64, 'ind'), 0)]) + '\n')
