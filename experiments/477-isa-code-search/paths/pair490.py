#!/usr/bin/env python3
"""pair490.py K: n8 against w484's pkb and mad arms on the same rings (seed 2024): gain in bits over exact L16 mad with 95 % bootstrap CI by ring, and n8 L20 against pkb L22 / L24 at equal path counts and at 2^18."""
import json, glob, math, random, collections, sys, os
random.seed(490); K = sys.argv[1]; A = collections.defaultdict(dict); W = {}
for f in glob.glob(f"r/p3.*@{K}@*"):
    if f.endswith(".part"): continue
    arm, _, i = f[5:].split("@"); j = json.load(open(f))
    if arm == "mad-L16":
        for r in j["res"]:
            for q, d in enumerate(r["D"]): A[arm, r["rel"]][int(i) + q] = d
    else: A[arm][int(i)] = j["res"][0]["D"][0]; W[arm] = j["evals_per_weight"] / max(1, j["stream"] // 256) / 131072
B = min((v for k, v in A.items() if k[0] == "mad-L16"), key=lambda v: sum(v.values())); L16 = {i: sum(B[i + q] for q in range(8)) / 8 for i in range(0, 768, 8)}
def ci(a, b):
    k = [i for i in a if i in b]; u = [(a[i], b[i]) for i in k]; g = lambda q: -math.log(sum(x for x, _ in q) / sum(y for _, y in q), 4); s = sorted(g([random.choice(u) for _ in u]) for _ in range(2000)); return f"{g(u):+.4f} [{s[50]:+.4f}, {s[1949]:+.4f}] ({8 * len(k)} tiles)"
print(f"K {K}: over exact L16 mad")
for lm in range(14, 19):
    for L in (20, 22, 24):
        print(f"  2^{lm} L{L} " + "  ".join(f"{c} {ci(A[f'L{L}M{lm}-{c}'], L16)}" for c in ("mad", "pkb", "n8", "n8x") if len(A.get(f'L{L}M{lm}-{c}', {})) >= 48) + f"  work x{W.get(f'L{L}M{lm}-n8', 0):.1f}")
print("n8 L20 against:")
for lm in range(14, 19):
    for c in ("L20M%d-pkb", "L22M%d-pkb", "L24M%d-pkb", "L22M%d-n8", "L24M%d-n8"):
        c = c % lm
        if len(A.get(c, {})) >= 48 and f"L20M{lm}-n8" in A: print(f"  2^{lm}: {c:12s} {ci(A[f'L20M{lm}-n8'], A[c])}")
print("path count, n8 L20, over its own 2^18 (exact at L20):"); [print(f"  2^{lm} {ci(A[f'L20M{lm}-n8'], A['L20M18-n8'])}") for lm in (14, 15, 16, 17)]
