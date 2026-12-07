#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""rqpaired306.py RUNS_DIR OUT_MD [--base BASE.eval.json] (w306) -- per requantized arm: the j217 read after the production re-encode of the freed tensor (RUN/rq-eval/eval.json,
all 166 docs) against (i) BASE (the release, w298's base.eval.json), (ii) the dense freed state at the end of training (last full read in judge.jsonl), (iii) the start (the freed
ORIGINAL weight, judge.jsonl row 0); on all / even / odd docs. Pairs via tools/mix/robust_paired.py (#274): B vs A, HL ratio (typical document, 90 % document bootstrap), ratio of
means, docs better / worse, tail guard. Ratios < 1 = B better."""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("runs"); ap.add_argument("out"); ap.add_argument("--base", required=True)
ap.add_argument("--robust", default="/workspace/forks/radiance-ktq-research-w274/tools/mix"); a = ap.parse_args(); sys.path.insert(0, a.robust)
import robust_paired as RP
d = json.load(open(a.base))["docs"]; BS = np.array([x["kl_sum"] for x in d]); BN = np.array([x["rows"] for x in d]); n_all = len(d)
def full(rec):
    s = np.zeros(n_all)
    for i, r, k in rec["docs"]: s[i] = k
    return s
md = ["| arm | B vs A | docs | KL A → B | HL ratio (90 % CI) | ratio of means | docs B<A / B>A | guard |", "|---|---|---|---|---|---|---|---|"]
for arm in sorted(x for x in os.listdir(a.runs) if os.path.exists(f"{a.runs}/{x}/rq-eval/eval.json")):
    rq = np.array([x["kl_sum"] for x in json.load(open(f"{a.runs}/{arm}/rq-eval/eval.json"))["docs"]])
    J = [json.loads(l) for l in open(f"{a.runs}/{arm}/judge.jsonl")]; J = sorted({r["thr"]: r for r in J}.values(), key=lambda r: r["thr"])
    st, en = full(J[0]), full(J[-1]); assert J[-1]["full"]
    for nm, B, A in (("RQ vs BASE", rq, BS), ("RQ vs dense end", rq, en), ("RQ vs start (freed original)", rq, st), ("dense end vs BASE", en, BS), ("dense end vs start", en, st)):
        for half, m in (("all", np.ones(n_all, bool)), ("odd", np.arange(n_all) % 2 == 1), ("even", np.arange(n_all) % 2 == 0)):
            m = m & (BN > 0); r = RP.decide(A[m], B[m], BN[m])
            md.append(f"| {arm} | {nm} | {half} ({int(m.sum())}) | {A[m].sum() / BN[m].sum():.5f} → {B[m].sum() / BN[m].sum():.5f} | {r['hl_ratio']:.4f} ({r['hl_ci'][0]:.4f}–{r['hl_ci'][1]:.4f}) | {r['ratio_of_means']:.4f} | {r['docs_better']} / {r['docs_worse']} | {'FIRED' if r['guard_fired'] else 'ok'} |")
open(a.out, "w").write("\n".join(md) + "\n"); print("\n".join(md))
