#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""paired298.py RUNS_DIR OUT_DIR -- w298: paired per-document reads of the 27B free-then-requant lanes on the held-out golden (qad298 --eval-only eval.json).

RUNS_DIR/<lane>/eval/eval.json = {docs: [{i, tokens, rows, kl_sum}]} (scored gen rows only). Pairs (B vs A, B / A < 1 = B better) through
tools/mix/robust_paired.py (#274: Hodges-Lehmann ratio of per-document KL ratios, 90 % document bootstrap, tail guard, ratio of means).
Pass rule (written before the data): ALT vs CTL real = HL ratio < 1 with the 90 % CI upper < 1 and the tail guard not fired.
Writes OUT_DIR/pairs.json, pairs.md, perdoc.csv."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("out")
ap.add_argument("--robust", default="/workspace/forks/rad-exl3-mix-w274/tools/mix")
ap.add_argument("--pairs", default="alt:ctl,alt:base,ctl:base,zero:base,alt:zero,zero:ctl")
a = ap.parse_args(); sys.path.insert(0, a.robust)
import robust_paired as RP

S, N = {}, None
for l in sorted(os.listdir(a.runs)):
    p = f"{a.runs}/{l}/eval/eval.json"
    if l.endswith(".eval.json"): p, l = f"{a.runs}/{l}", l[:-len(".eval.json")]
    if not os.path.exists(p): continue
    d = json.load(open(p))["docs"]
    s = np.array([x["kl_sum"] for x in d]); n = np.array([x["rows"] for x in d])
    if N is None: N = n
    assert (N == n).all(), f"{l}: documents / rows differ"
    S[l] = s
os.makedirs(a.out, exist_ok=True)
lanes = sorted(S)
with open(f"{a.out}/perdoc.csv", "w") as f:
    f.write("doc,scored_rows," + ",".join(lanes) + "\n")
    for i in range(len(N)): f.write(f"{i},{N[i]}," + ",".join(f"{S[l][i]:.6f}" for l in lanes) + "\n")
tot = {l: float(S[l].sum() / N.sum()) for l in lanes}
res = {"lanes": tot, "docs_scored": int((N > 0).sum()), "rows": int(N.sum()), "pairs": {}}
md = ["| pair (B vs A) | KL A → B | HL ratio (90 % CI) | ratio of means | docs B<A / B>A | guard | verdict |", "|---|---|---|---|---|---|---|"]
for pr in a.pairs.split(","):
    b, c = pr.split(":")
    if b not in S or c not in S: continue
    ok = N > 0
    d = RP.decide(S[c][ok], S[b][ok], N[ok])
    res["pairs"][f"{b} vs {c}"] = d
    md.append(f"| {b.upper()} vs {c.upper()} | {tot[c]:.5f} → {tot[b]:.5f} | {d['hl_ratio']:.4f} ({d['hl_ci'][0]:.4f}–{d['hl_ci'][1]:.4f}) | {d['ratio_of_means']:.4f} | {d['docs_better']} / {d['docs_worse']} | "
              f"{'FIRED: ' + '; '.join(d['guard']['reasons']) if d['guard_fired'] else 'ok'} | {d['decision']} |")
json.dump(res, open(f"{a.out}/pairs.json", "w"), indent=1)
open(f"{a.out}/pairs.md", "w").write("\n".join(md) + "\n")
print("\n".join(md)); print(json.dumps(tot))
