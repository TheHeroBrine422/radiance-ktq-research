#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""early347.py A_TRAIN B_TRAIN [--steps N] [--json OUT] (w347, INDEX #335): paired per-step train KL of two runs on the SAME plan and order (FV at lr 1e-4 vs FVb
at 2.5e-5: identical batches step by step), per step and per corpus tag. Used for the G1 decision (does FV's damage start in steps 1-10?) and, on the
guard arms, for the bitwise-prefix check vs FV (identical train_kl / gnorm until the guard first acts). Last record of a step wins (resumed runs)."""
import argparse, json, math
ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--steps", type=int, default=50); ap.add_argument("--json", default=None)
x = ap.parse_args()


def load(p):
    d = {}
    for l in open(p):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get("what") == "main": d[r["step"]] = r
    return d


A, B = load(x.a), load(x.b); out = []
print("step  lr_a      kl_a     kl_b     a/b    gn_a   gn_b   clipdoc a/b  tags a/b")
for s in range(1, x.steps + 1):
    a, b = A.get(s), B.get(s)
    if not a or not b: print(s, "missing"); continue
    tr = {t: a["by"][t] / b["by"][t] for t in a["by"] if b["by"].get(t, 0) > 0}
    rec = {"step": s, "lr_a": a["lr"], "kl_a": a["train_kl"], "kl_b": b["train_kl"], "ratio": a["train_kl"] / b["train_kl"] if b["train_kl"] else None,
           "gn_a": a.get("gnorm"), "gn_b": b.get("gnorm"), "clip_doc": [a.get("clip_doc"), b.get("clip_doc")], "tags": tr, "same_rows": a["rows"] == b["rows"]}
    out.append(rec)
    f3 = lambda v: "  n/a" if v is None else f"{v:.3f}"
    print(f'{s:4d}  {a["lr"]:.2e}  {a["train_kl"]:.5f}  {b["train_kl"]:.5f}  {f3(rec["ratio"])}  {f3(a.get("gnorm"))}  {f3(b.get("gnorm"))}  {a.get("clip_doc")}/{b.get("clip_doc")}  '
          + " ".join(f"{t}:{v:.3f}" for t, v in sorted(tr.items())) + ("" if rec["same_rows"] else "  ROWS DIFFER"))
for lo, hi in ((1, 8), (9, 10), (11, 25), (26, 50)):
    r = [z["ratio"] for z in out if lo <= z["step"] <= hi and z["ratio"]]
    if r: print(f"steps {lo}-{hi}: geo-mean a/b {math.exp(sum(map(math.log, r)) / len(r)):.4f}, max {max(r):.3f}, n {len(r)}")
if x.json: json.dump(out, open(x.json, "w"), indent=0)
