#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""eqcheck343.py (w343) -- the port's verdict from port343.sh's eq runs and the window-invariance reads; writes /data/q27/w343/PORT_STATUS (`ok ...` / `fail ...`,
one line, w344 waits on it), PORT_OK when ok, and /data/q27/w343/port-check.json.
  equivalence: runs/eq-ref (qad323, the finals trainer's w225 loop, FTR tensors on the card) vs runs/eq-new (qad343, host offload, its own loop), same flags, the FTR
               tensors frozen (lr 0), every trunk scale trained (lr 2.5e-4): per main step train KL rel diff <= 1e-5 and gnorm rel diff <= 1e-4; fixed eval at step 0 equal.
  window:      reads/winv-q1024 vs reads/winv-q16384 (qad323 --eval-only, the same two calib docs of 33k / 39k tokens read in 1,024- vs 16,384-token segments): per-doc
               KL sum rel diff <= 1e-3 (the rounding-level tier: the same forward math, different kernel shapes / reduction order)."""
import json, os
W = "/data/q27/w343"


def steps(p):
    out = {}
    for l in open(p):
        z = json.loads(l)
        if z.get("what") == "main": out[z["step"]] = z
    return out


def rel(x, y): return abs(x - y) / max(abs(x), 1e-30)


res = {"eq": None, "window": None}; ok = True; msg = []
a, b = steps(f"{W}/runs/eq-ref/train.jsonl"), steps(f"{W}/runs/eq-new/train.jsonl")
ks = sorted(set(a) & set(b))
eq = [{"step": k, "kl_ref": a[k]["train_kl"], "kl_new": b[k]["train_kl"], "kl_rel": rel(a[k]["train_kl"], b[k]["train_kl"]), "gn_ref": a[k]["gnorm"], "gn_new": b[k]["gnorm"],
       "gn_rel": rel(a[k]["gnorm"], b[k]["gnorm"]), "rows": [a[k]["rows"], b[k]["rows"]], "peak": [a[k].get("peak_gib"), a[k].get("peak_gib_b"), b[k].get("peak_gib"), b[k].get("peak_gib_b")],
       "wall": [a[k]["wall"], b[k]["wall"]]} for k in ks]
fa = [json.loads(l) for l in open(f"{W}/runs/eq-ref/fixed.jsonl")] if os.path.exists(f"{W}/runs/eq-ref/fixed.jsonl") else []
fb = [json.loads(l) for l in open(f"{W}/runs/eq-new/fixed.jsonl")] if os.path.exists(f"{W}/runs/eq-new/fixed.jsonl") else []
fix = [{"step": x["step"], "kl_ref": x["kl"], "kl_new": y["kl"], "rel": rel(x["kl"], y["kl"])} for x, y in zip(fa, fb)]
e_ok = len(ks) >= 4 and all(r["kl_rel"] <= 1e-5 and r["gn_rel"] <= 1e-4 and r["rows"][0] == r["rows"][1] for r in eq) and all(f["rel"] <= 1e-5 for f in fix)
bit = all(r["kl_rel"] == 0 for r in eq)
res["eq"] = {"steps": eq, "fixed": fix, "pass": e_ok, "bitwise_kl": bit}
ok &= e_ok
msg.append(f"equivalence {'PASS' if e_ok else 'FAIL'} ({len(ks)} steps, train KL max rel {max([r['kl_rel'] for r in eq] or [1]):.2e}{' (bitwise)' if bit else ''}, gnorm max rel {max([r['gn_rel'] for r in eq] or [1]):.2e})")
pa, pb = f"{W}/reads/winv-q1024/eval-calibL.json", f"{W}/reads/winv-q16384/eval-calibL.json"
if os.path.exists(pa) and os.path.exists(pb):
    A = {d["i"]: d for d in json.load(open(pa))["docs"]}; B = {d["i"]: d for d in json.load(open(pb))["docs"]}
    win = [{"doc": i, "tokens": A[i]["tokens"], "rows": A[i]["rows"], "kl_q1024": A[i]["kl_sum"], "kl_q16384": B[i]["kl_sum"], "rel": rel(A[i]["kl_sum"], B[i]["kl_sum"])} for i in sorted(A)]
    w_ok = all(w["rel"] <= 1e-3 and w["rows"] == B[w["doc"]]["rows"] for w in win)
    res["window"] = {"docs": win, "pass": w_ok}; ok &= w_ok
    msg.append(f"window invariance {'PASS' if w_ok else 'FAIL'} (KL sum rel diff {', '.join(format(w['rel'], '.1e') for w in win)})")
else:
    ok = False; msg.append("window invariance PENDING")
json.dump(res, open(f"{W}/port-check.json", "w"), indent=1)
line = ("ok " if ok else "fail ") + "; ".join(msg)
if "PENDING" in line: line = "pending " + "; ".join(msg)
open(f"{W}/PORT_STATUS.part", "w").write(line + "\n"); os.replace(f"{W}/PORT_STATUS.part", f"{W}/PORT_STATUS")
if ok: open(f"{W}/PORT_OK", "w").write(line + "\n")
print(line)
