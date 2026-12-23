#!/usr/bin/env python3
"""p3ana490.py (w490: w484's p3ana.py plus n8, paired with mad and pkb): p3ana.py (in p3/): the read arms of part3.py: gain in bits over exact L16 mad (one tile a ring) on the same tiles, 95 % CI by ring; encoder work = candidates a weight over exact L16's 2 x 2^16; CPU seconds a tile;
pkb over mad in the same window and beam, paired."""
import json, glob, math, random, collections, sys
random.seed(484); A = collections.defaultdict(dict); I = collections.defaultdict(list)
for f in glob.glob("r/p3.*@*@*"):
    if f.endswith(".part"): continue
    arm, K, i = f[5:].split("@"); j = json.load(open(f)); w = max(1, j["stream"] // 256)
    for r in j["res"]:
        if arm == "mad-L16": [A[K, arm, r["rel"]].__setitem__(int(i) + q, d) for q, d in enumerate(r["D"])]
        else: A[K, arm][int(i)] = (r["D"][0], w); I[K, arm].append((j["evals_per_weight"] / w, j["s_per_tile"] / w))
def ci(u):
    g = lambda q: -math.log(sum(a for a, _ in q) / sum(b for _, b in q), 4); s = sorted(g([random.choice(u) for _ in u]) for _ in range(1000)); return f"{g(u):+.4f} [{s[25]:+.4f}, {s[974]:+.4f}]"
for K in (sys.argv[1:] or ("2", "2.5", "3", "4")):
    B = min((v for k, v in A.items() if k[0] == K and k[1] == "mad-L16"), key=lambda v: sum(v.values()), default=None)
    if not B: continue
    print(f"K {K}  exact L16 mad K_eff {-math.log(sum(B.values()) / len(B), 4):.4f}")
    for (k, arm) in sorted(x for x in A if len(x) == 2 and x[0] == K):
        a = A[k, arm]; u = [(d * w, sum(B[i + q] for q in range(w))) for i, (d, w) in sorted(a.items()) if all(i + q in B for q in range(w))]
        if len(u) < 4: continue
        e, t = (sum(x) / len(x) for x in zip(*I[k, arm])); o = arm.replace("-pkb", "-mad"); p = ""
        if o != arm and (K, o) in A: v = [(a[i][0], A[K, o][i][0]) for i in sorted(a) if i in A[K, o]]; p = "  over mad " + ci(v) if len(v) > 3 else ""
        p += "".join("  over " + z + " " + ci([(a[i][0], A[K, x][i][0]) for i in sorted(a) if i in A[K, x]]) for z in ("mad", "pkb") for x in [arm.replace("-n8", "-" + z)] if x != arm and (K, x) in A)
        print(f"  {arm:16s} {ci(u)}  tiles {sum(w for _, w in a.values()):4d}  work x{e / 131072:.2f}  cpu {t:.2f} s/tile{p}")
