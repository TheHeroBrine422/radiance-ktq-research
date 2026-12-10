#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""arms331.py -- per FTR arm: harm on the recurring-bad F-CX A set (wildchat long-chat 0033/0037/0046/0049) vs the arm's typical-document gain
(median log r over the other CX A docs) and its XC A gain; by family / layer. Input raw/w331raw.json. Markdown on stdout."""
import json, re, numpy as np
from scipy.stats import spearmanr
d = json.load(open("raw/w331raw.json")); R = d["reads"]; M = d["meta"]["cx"]
BAD = {int(i) for i, m in M.items() if m["xg_id"] in ("f314-cx-0033", "f314-cx-0037", "f314-cx-0046", "f314-cx-0049")}
def lr(arm, p, ref="w323/base2.50"):
    a = {int(i): v[0] for i, v in R[f"{ref}/{p}A"]["docs"].items()}; b = {int(i): v[0] for i, v in R[f"{arm}/{p}A"]["docs"].items()}
    return {i: np.log(b[i] / a[i]) for i in a}
arms = sorted({k.rsplit("/", 1)[0] for k in R if k.endswith("-rq/cxA") or k.endswith("-dense/cxA")})
rows = []
for a in arms:
    c = lr(a, "cx"); x = lr(a, "xc")
    bad = np.mean([c[i] for i in BAD]); typ = np.median([v for i, v in c.items() if i not in BAD]); tx = np.median(list(x.values()))
    rows.append((a, bad, typ, tx))
print("| arm | mean log r on the 4 wildchat long chats | median log r other CX A docs | median log r XC A |\n|---|---|---|---|")
for a, b, t, x in sorted(rows, key=lambda r: -r[1]): print(f"| {a} | {b:+.3f} (x{np.exp(b):.2f}) | {t:+.4f} | {x:+.4f} |")
r = np.array([[b, t, x] for _, b, t, x in rows])
print(f"\nSpearman(harm on the 4, typical CX gain) = {spearmanr(r[:, 0], r[:, 1])[0]:.3f} (negative = bigger gain, more harm); with XC gain {spearmanr(r[:, 0], r[:, 2])[0]:.3f}; n = {len(rows)}")
ctl = [k.rsplit("/", 1)[0] for k in R if k.endswith("-ctl/cxA")]
print("ctl (bf16 window, untrained) harm on the 4: " + ", ".join(f"{a.split('/')[1]} {np.mean([lr(a, 'cx')[i] for i in BAD]):+.3f}" for a in sorted(ctl)))
for s in ("w323/mix2.50-on-s0", "w323/mix2.50-on-s1", "w323/mix2.50-off-s0", "w323/mix2.50-off-s1", "w323/base4.00"):
    print(f"{s}: harm on the 4 {np.mean([lr(s, 'cx')[i] for i in BAD]):+.3f}, median other {np.median([v for i, v in lr(s, 'cx').items() if i not in BAD]):+.4f}")
