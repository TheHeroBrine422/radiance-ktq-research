#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""layer331.py -- single-tensor FTR arms (rq): harm on the 4 wildchat long chats vs trained layer; blow-ups (> 1.5x) outside the 4 + the two
base-lucky oasst2 docs (0171, 0120). Input raw/w331raw.json."""
import json, re, numpy as np
from scipy.stats import spearmanr
d = json.load(open("raw/w331raw.json")); R = d["reads"]; M = d["meta"]["cx"]
ids = lambda *x: {int(i) for i, m in M.items() if m["xg_id"] in x}
BAD = ids("f314-cx-0033", "f314-cx-0037", "f314-cx-0046", "f314-cx-0049"); LUCKY = ids("f314-cx-0171", "f314-cx-0120")
def lr(arm, p="cx"):
    a = {int(i): v[0] for i, v in R[f"w323/base2.50/{p}A"]["docs"].items()}; b = {int(i): v[0] for i, v in R[f"{arm}/{p}A"]["docs"].items()}
    return {i: np.log(b[i] / a[i]) for i in a}
out = []
for k in sorted(R):
    w, a, s = k.split("/")
    if s != "cxA" or not a.endswith("-rq") or a[0] in "JSW": continue
    L = int(re.search(r"(\d+)-rq$", a).group(1)); c = lr(f"{w}/{a}")
    out.append((L, a, np.mean([c[i] for i in BAD]), sum(v > np.log(1.5) for i, v in c.items() if i not in BAD | LUCKY), np.median([v for i, v in c.items() if i not in BAD])))
print("| layer | arm | mean log r on the 4 | other blow-ups > 1.5x (excl. 4 + 2 base-lucky) | median log r other CX A |\n|---|---|---|---|---|")
for L, a, h, n, t in sorted(out): print(f"| {L} | {a} | {h:+.3f} (x{np.exp(h):.2f}) | {n} | {t:+.4f} |")
o = np.array([(L, h) for L, _, h, _, _ in out])
print(f"\nSpearman(layer, harm) = {spearmanr(o[:, 0], o[:, 1])[0]:.3f} over {len(o)} single arms")
for lo, hi in ((0, 20), (20, 40), (40, 64)):
    q = (o[:, 0] >= lo) & (o[:, 0] < hi); print(f"- layers [{lo}, {hi}): {q.sum()} arms, mean harm x{np.exp(o[q, 1].mean()):.2f}")
