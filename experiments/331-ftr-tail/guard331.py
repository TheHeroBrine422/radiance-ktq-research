#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""guard331.py -- how often the #274 tail guard fires on F-CX A / F-XC A for the FTR rq arms and the plain re-encode references, with all documents
and without the recurring set (4 wildchat long chats) / without the 4 + the 2 base-lucky oasst2 docs. robust_paired.py = w323's copy (#274)."""
import json, numpy as np, robust_paired as rp
d = json.load(open("raw/w331raw.json")); R = d["reads"]; M = d["meta"]["cx"]
ids = lambda *x: {int(i) for i, m in M.items() if m["xg_id"] in x}
B4 = ids("f314-cx-0033", "f314-cx-0037", "f314-cx-0046", "f314-cx-0049"); B6 = B4 | ids("f314-cx-0171", "f314-cx-0120")
def ab(arm, p, drop=()):
    a = R[f"w323/base2.50/{p}A"]["docs"]; b = R[f"{arm}/{p}A"]["docs"]; k = [i for i in a if int(i) not in drop]
    return np.array([a[i][0] for i in k]), np.array([b[i][0] for i in k])
groups = {"FTR rq": sorted({k.rsplit('/', 1)[0] for k in R if k.endswith('-rq/cxA')}),
          "FTR dense": sorted({k.rsplit('/', 1)[0] for k in R if k.endswith('-dense/cxA')}),
          "ctl (bf16 window, untrained)": sorted({k.rsplit('/', 1)[0] for k in R if k.endswith('-ctl/cxA')}),
          "plain re-encode (mix2.50 on-s1 / off-s0 / off-s1)": ["w323/mix2.50-on-s1", "w323/mix2.50-off-s0", "w323/mix2.50-off-s1"]}
print("| arms | n | CX A guard fired: all docs | without the 4 | without the 6 | XC A guard fired |\n|---|---|---|---|---|---|")
for g, arms in groups.items():
    f = [sum(rp.tail_guard(*ab(a, "cx", drop))[0] for a in arms) for drop in ((), B4, B6)]
    fx = sum(rp.tail_guard(*ab(a, "xc"))[0] for a in arms)
    print(f"| {g} | {len(arms)} | {f[0]} | {f[1]} | {f[2]} | {fx} |")
for a in groups["plain re-encode (mix2.50 on-s1 / off-s0 / off-s1)"]:
    for p in ("cx", "xc"):
        fired, g = rp.tail_guard(*ab(a, p)); print(f"- {a} {p}A: fired {fired} {g['reasons']}")
