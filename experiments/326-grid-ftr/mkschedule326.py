#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""mkschedule326.py [LAYERS=64] > schedule.json (w326) -- the sliding-grid FTR rounds (fixed once; grid326.py reads schedule.json, never this script).
Round k (1..16) has offset n_k from the spread order 0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15 and trains jointly:
  4 MLP down_proj at layers n + 16 i (i = 0..3)                                  -> over 16 rounds every layer's down_proj once;
  4 mixer writers with targets t = (n + 8 + 16 i) mod 64: one attention self_attn.o_proj (layer = 3 mod 4) and three GDN linear_attn.out_proj,
  each moved to a layer of its type at most 2 layers from its target.
The brief's strict rotation (the attention slot i = k mod 4), full coverage and the ≤ 2 shift limit can't all hold together: the rotation groups the attention targets
in 4 depth bands, and covering every layer would need shifts of 17-20. The lead decided (12-10, option A): keep coverage and the shift limit. One ILP (scipy milp)
chooses each round's attention slot and assigns layers so that every layer's mixer writer is trained exactly once over the 16 rounds, every round has exactly one
o_proj, and every shift is ≤ 2, minimizing the summed squared shift. Layer types: attention at l % 4 == 3 (the model config's layer_types; grid326.py checks
them again via fam323)."""
import json, sys
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

NL = int(sys.argv[1]) if len(sys.argv) > 1 else 64
OFF = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]
MAXSHIFT = 2
attn = lambda l: l % 4 == 3
V = [(k, i, l, l - (n + 8 + 16 * i) % NL) for k, n in enumerate(OFF) for i in range(4) for l in range(NL) if abs(l - (n + 8 + 16 * i) % NL) <= MAXSHIFT]
cost = np.array([d * d + (0.01 if d < 0 else 0.0) for _, _, _, d in V])          # ties: prefer the later layer
rows, lb, ub = [], [], []
for k in range(16):
    for i in range(4): rows.append([1.0 * (v[0] == k and v[1] == i) for v in V]); lb.append(1); ub.append(1)     # each slot one layer
    rows.append([1.0 * (v[0] == k and attn(v[2])) for v in V]); lb.append(1); ub.append(1)                       # one o_proj per round
for l in range(NL): rows.append([1.0 * (v[2] == l) for v in V]); lb.append(1); ub.append(1)                       # each layer's writer once
r = milp(cost, constraints=LinearConstraint(np.array(rows), lb, ub), integrality=np.ones(len(V)), bounds=Bounds(0, 1))
assert r.status == 0, r.message
sel = [V[j] for j in range(len(V)) if r.x[j] > 0.5]
out = {"layers": NL, "offsets": OFF, "max_shift": MAXSHIFT, "objective_sum_sq_shift": round(float(sum(v[3] ** 2 for v in sel))), "rounds": []}
for k, n in enumerate(OFF):
    mix = sorted([v for v in sel if v[0] == k], key=lambda v: v[1])
    downs = [f"down{(n + 16 * i) % NL}" for i in range(4)]
    mixers = [("o" if attn(l) else "out") + str(l) for _, _, l, _ in mix]
    out["rounds"].append({"round": k + 1, "offset": n, "downs": downs, "mixers": mixers, "mixer_targets": [(n + 8 + 16 * i) % NL for i in range(4)],
                          "shifts": [d for *_, d in mix], "attn_slot": [i for _, i, l, _ in mix if attn(l)][0], "tags": downs + mixers})
lay = sorted(int(t.lstrip("downut")) for R in out["rounds"] for t in R["mixers"]); assert lay == list(range(NL)), lay
lay = sorted(int(t[4:]) for R in out["rounds"] for t in R["downs"]); assert lay == list(range(NL)), lay
json.dump(out, sys.stdout, indent=1); print()
