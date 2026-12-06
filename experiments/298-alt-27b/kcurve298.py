#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""kcurve298.py EVALS_DIR OUT.md -- w298: j217 reads of ALT / CTL after k = 1..8 tensors (alt-k<k>.eval.json, k = 8: alt.eval.json), paired per document
(robust_paired.py: HL ratio + 90 % bootstrap CI, ratio of means, ratio of means without the 3 documents of largest |ALT - CTL| KL mass, guard)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/forks/rad-exl3-mix-w274/tools/mix")
import robust_paired as RP
D, OUT = sys.argv[1:3]
def load(p):
    d = json.load(open(p))["docs"]; return np.array([x["kl_sum"] for x in d]), np.array([x["rows"] for x in d])
base, N = load(f"{D}/base.eval.json")
rows = ["| k tensors (L40..) | KL/row BASE / CTL / ALT | ALT vs CTL: HL (90 % CI) | ratio of means | RoM w/o top-3 docs | guard | ALT vs BASE HL | CTL vs BASE HL | ALT vs BASE RoM | CTL vs BASE RoM |", "|---|---|---|---|---|---|---|---|---|---|"]
ok = N > 0
for k in range(1, 9):
    pa, pc = (f"{D}/alt.eval.json", f"{D}/ctl.eval.json") if k == 8 else (f"{D}/alt-k{k}.eval.json", f"{D}/ctl-k{k}.eval.json")
    if not (os.path.exists(pa) and os.path.exists(pc)): continue
    a, _ = load(pa); c, _ = load(pc)
    d = RP.decide(c[ok], a[ok], N[ok]); o = np.argsort(-(a - c))[:3]; m = np.ones(len(a), bool); m[o] = False
    da = RP.decide(base[ok], a[ok], N[ok]); dc = RP.decide(base[ok], c[ok], N[ok])
    rows.append(f"| {k} | {base.sum() / N.sum():.5f} / {c.sum() / N.sum():.5f} / {a.sum() / N.sum():.5f} | {d['hl_ratio']:.4f} ({d['hl_ci'][0]:.4f}–{d['hl_ci'][1]:.4f}) | {d['ratio_of_means']:.4f} | "
                f"{a[m].sum() / c[m].sum():.4f} | {'FIRED' if d['guard_fired'] else 'ok'} | {da['hl_ratio']:.4f} ({da['hl_ci'][0]:.4f}–{da['hl_ci'][1]:.4f}) | {dc['hl_ratio']:.4f} ({dc['hl_ci'][0]:.4f}–{dc['hl_ci'][1]:.4f}) | {da['ratio_of_means']:.4f} | {dc['ratio_of_means']:.4f} |")
open(OUT, "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
