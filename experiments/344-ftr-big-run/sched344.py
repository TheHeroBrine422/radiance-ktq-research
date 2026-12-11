#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""sched344.py [--json OUT] -- w344: the sparse FTR round schedule of the big run (Qwen3.8-27B: 64 layers, full attention at l % 4 == 3, GDN elsewhere).
A round = 4 writers, one per 16-layer region: slot 0 MLP down, slot 1 attention o_proj (the nearest attention layer to the nominal one; MLP down once a region's four attention layers are used), slot 2 GDN out_proj, slot 3 MLP down; the E5 sp4 pattern (down4, o19, out36, down52,
INDEX #327: F2-CX A HL 0.9546 vs shipped, LC-A 0.907 at 8k / lr 1e-4) is round 1 exactly. Later rounds shift the nominal layers by offsets 8, 4, 12, 2, 10, 6, 14 (rounds 2..8), so every tensor of rounds 1-6 is >= 2 layers from any tensor
of an earlier round (rounds 7-8: >= 1, a conditional tail: 32 tensors cannot all sit 2 apart). P10 = rounds 1-4, P15 = rounds 1-6, P20 = rounds 1-8."""
import json, re, sys
OFFS = [0, 8, 4, 12, 2, 10, 6, 14]
ATT = lambda l: l % 4 == 3


def near(n, pred, used, lo=0, hi=63, gap=2):
    for d in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
        l = n + d
        if lo <= l <= hi and pred(l) and all(abs(l - u) >= gap for u in used): return l
    raise SystemExit(f"no layer near {n}")


def build():
    used = []; rounds = []
    for r, o in enumerate(OFFS):
        ts = []; gap = 2 if r < 6 else 1                    # 32 tensors cannot all sit 2 layers apart once attention layers are used: rounds 7-8 allow neighbours (never the same layer)
        base = [4 + o, 20 + o, 36 + o, 52 + o] if r == 0 else [(o + 4 + 16 * i) % 64 for i in range(4)]       # round 1 = sp4's nominal layers 4, 19 (o), 36, 52
        for i, n in enumerate(base):
            if r == 0 and i == 1: l = 19; fam = "o"                                                    # sp4's o19 (nominal 20 would be GDN: nearest attention layer 19)
            elif i == 1:
                try: l = near(n, ATT, used, gap=gap); fam = "o"
                except SystemExit: l = near(n, lambda x: not ATT(x), used, gap=gap); fam = "down"          # the region's attention layers are used up (4 a region)
            elif i == 2: l = near(n, lambda x: not ATT(x), used, gap=gap); fam = "out"
            else: l = near(n, lambda x: True, used, gap=gap); fam = "down"
            if i == 3 and r == 0: l = 52
            if i == 0 and r == 0: l = 4
            if i == 2 and r == 0: l = 36
            ts.append(f"{fam}{l}"); used.append(l)
        rounds.append(ts)
    return rounds


R = build()
for k, ts in enumerate(R, 1):
    prev = [int(re.sub(r"\D", "", t)) for rr in R[:k - 1] for t in rr]; cur = [int(re.sub(r"\D", "", t)) for t in ts]
    md = min([abs(a - b) for a in cur for b in prev] or [99]); mi = min(abs(cur[i] - cur[j]) for i in range(4) for j in range(i + 1, 4))
    print(f"round {k}: {','.join(ts)}   min distance to earlier rounds {md}, within round {mi}")
if "--json" in sys.argv: json.dump(R, open(sys.argv[sys.argv.index("--json") + 1], "w"))
