#!/usr/bin/env python3
"""lp293cmp.py A.json B.json [--label L] -- w293: two builds' lp293.py files (same prompts): per prompt, positions up to and including the
first differing generated token (the contexts are equal there); at each, the KL of A's top-20 distribution to B's over the tokens both list
(renormalised), the chosen token's |d logprob|, and whether the 20 logprobs are bit-equal. Position 0 is the prefill's last row; 1+ are
1-row decode steps."""
import json, math, sys
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else ""
kls = {0: [], 1: []}; dlp = {0: [], 1: []}; eq = {0: 0, 1: 0}; n = {0: 0, 1: 0}; div = 0
for ra, rb in zip(A, B):
    for k, (x, y) in enumerate(zip(ra, rb)):
        c = 0 if k == 0 else 1
        pa = {t: l for t, l in x["top"][::-1]}; pb = {t: l for t, l in y["top"][::-1]}
        common = [t for t in pa if t in pb]
        za = sum(math.exp(pa[t]) for t in common); zb = sum(math.exp(pb[t]) for t in common)
        kl = sum(math.exp(pa[t]) / za * ((pa[t] - math.log(za)) - (pb[t] - math.log(zb))) for t in common) if common else float("nan")
        kls[c].append(kl); n[c] += 1; eq[c] += x["top"] == y["top"]
        if x["t"] == y["t"] and x["lp"] is not None and y["lp"] is not None: dlp[c].append(abs(x["lp"] - y["lp"]))
        if x["t"] != y["t"]:
            div += 1
            break
for c, name in ((0, "prefill row (pos 0)"), (1, "decode rows (pos 1+)")):
    if not n[c]: continue
    m = sum(kls[c]) / n[c]
    q = sorted(kls[c]); pct = lambda p: q[min(len(q) - 1, int(p * len(q)))]
    print(f"{label} {name}: {n[c]} positions, top-20 bit-equal {eq[c] / n[c]:.4f}, KL mean {m:.3e} median {pct(.5):.3e} p90 {pct(.9):.3e} "
          f"p99 {pct(.99):.3e} max {q[-1]:.3e}, chosen-token |dlogprob| mean {sum(dlp[c]) / max(1, len(dlp[c])):.3e} max {max(dlp[c] or [0]):.3e}")
print(f"{label} prompts whose greedy tokens differ within the window: {div} / {len(A)}")
