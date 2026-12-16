#!/usr/bin/env python3
"""encsum381.py DIR -- table of run_encspeed381.sh: per tensor / K / variant the mean over the two mirrored passes of the tool's quantize seconds (the encode), its stage
split, and the oracle-decode + proxy seconds (the error step), plus the ratios H_out / no H_out and #117 on / off."""
import collections, glob, json, os, sys
d = sys.argv[1]
R = collections.defaultdict(list)       # (tag, variant, K) -> [sec dict]
for f in sorted(glob.glob(f"{d}/*.jsonl")):
    tag, v, n, _ = os.path.basename(f).split(".")
    for l in open(f):
        j = json.loads(l)
        if "sec" in j: R[(tag, v, j["K"])].append(j["sec"])
mean = lambda L, k: sum(x[k] for x in L) / len(L)
print("| tensor | K | variant | encode s (quantize) | viterbi | feedback | factor+prep+gscale | refit+pack | cd | oracle decode s | record proxy s |\n|---|---|---|---|---|---|---|---|---|---|---|")
names = {"A": "H_out + #117 (default)", "B": "no H_out (one-sided)", "C": "H_out, #117 off"}
for (tag, v, K), L in sorted(R.items(), key=lambda kv: (kv[0][0], str(kv[0][2]), kv[0][1])):
    m = lambda k: mean(L, k)
    print(f"| {tag} | {K} | {names[v]} | {m('quantize'):.2f} | {m('viterbi'):.2f} | {m('feedback'):.2f} | {m('factor') + m('prep') + m('gscale'):.2f} | {m('refit') + m('pack'):.2f} | {m('cd'):.2f} | {m('oracle_decode'):.2f} | {m('record_proxy'):.2f} |")
print("\nratios (mean of the mirrored passes): H_out cost = A / B, #117 cost = A / C")
for tag in sorted({t for t, _, _ in R}):
    for K in sorted({k for t, _, k in R if t == tag}, key=str):
        try: print(f"  {tag} K{K}: H_out x{mean(R[(tag, 'A', K)], 'quantize') / mean(R[(tag, 'B', K)], 'quantize'):.2f}   #117 x{mean(R[(tag, 'A', K)], 'quantize') / mean(R[(tag, 'C', K)], 'quantize'):.3f}")
        except KeyError: pass
