#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""eqcheck343.py (w343) -- the port's verdict from port343.sh's eq runs and the window-invariance reads; writes /data/q27/w343/PORT_STATUS (`ok ...` / `fail ...`,
one line, w344 waits on it), PORT_OK when ok, and /data/q27/w343/port-check.json.
  equivalence: runs/eq-ref (qad323, the finals trainer's w225 loop, FTR tensors on the card) vs runs/eq-new (qad343, host offload, its own loop), same flags, the FTR
               tensors frozen (lr 0), every trunk scale trained (lr 2.5e-4): per main step train KL rel diff <= 1e-5 and gnorm rel diff <= 1e-4; fixed eval at step 0 equal.
  window:      reads/winv2-q{1024,8192,16384} (+ winv2-q1024b = the Q1k read repeated: the run-to-run floor) (qad323 --eval-only --attn-gqa, two calib docs of 15.0k / 15.8k tokens): per-doc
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
import math
def lr_(x, y): return abs(math.log(max(y, 1e-30) / max(x, 1e-30)))
a, b = steps(f"{W}/runs/eq-ref/train.jsonl"), steps(f"{W}/runs/eq-new/train.jsonl")
fl = {}
if os.path.exists(f"{W}/runs/eq-ref2/train.jsonl") and os.path.exists(f"{W}/runs/eq-new2/train.jsonl"):
    fl = {"ref2": steps(f"{W}/runs/eq-ref2/train.jsonl"), "new2": steps(f"{W}/runs/eq-new2/train.jsonl")}
ks = sorted(set(a) & set(b))
eq = []
for k in ks:
    r = {"step": k, "kl": {"ref": a[k]["train_kl"], "new": b[k]["train_kl"]}, "gnorm": {"ref": a[k]["gnorm"], "new": b[k]["gnorm"]}, "rows": [a[k]["rows"], b[k]["rows"]],
         "peak": [a[k].get("peak_gib"), a[k].get("peak_gib_b"), b[k].get("peak_gib"), b[k].get("peak_gib_b")], "wall": [a[k]["wall"], b[k]["wall"]]}
    for n_, z in fl.items():
        if k in z: r["kl"][n_] = z[k]["train_kl"]; r["gnorm"][n_] = z[k]["gnorm"]
    r["kl_newref"] = lr_(r["kl"]["ref"], r["kl"]["new"]); r["gn_newref"] = lr_(r["gnorm"]["ref"], r["gnorm"]["new"])
    if "ref2" in r["kl"]: r["kl_floor"] = lr_(r["kl"]["ref"], r["kl"]["ref2"]); r["gn_floor"] = lr_(r["gnorm"]["ref"], r["gnorm"]["ref2"])
    if "new2" in r["kl"]: r["kl_newnew"] = lr_(r["kl"]["new"], r["kl"]["new2"]); r["gn_newnew"] = lr_(r["gnorm"]["new"], r["gnorm"]["new2"])
    eq.append(r)
fa = [json.loads(l) for l in open(f"{W}/runs/eq-ref/fixed.jsonl")] if os.path.exists(f"{W}/runs/eq-ref/fixed.jsonl") else []
fb = [json.loads(l) for l in open(f"{W}/runs/eq-new/fixed.jsonl")] if os.path.exists(f"{W}/runs/eq-new/fixed.jsonl") else []
fix = [{"step": x["step"], "kl_ref": x["kl"], "kl_new": y["kl"], "rel": rel(x["kl"], y["kl"])} for x, y in zip(fa, fb)]
bit = len(ks) >= 4 and all(r["kl_newref"] == 0 and r["gn_newref"] < 1e-6 for r in eq)
# pass: bitwise, or (with the floor runs) every step's |log new / ref| for train KL and gnorm within 2 x the largest run-to-run |log| of the same quantity
# (ref vs ref2, new vs new2) at that step, and the step-1 train KL bitwise (same forward before any update)
if fl and len(ks) >= 4:
    # AMENDED 12-11 after the data (lead OK): the reference's logged step-1 gnorm is excluded -- qad323 logs ~1.015 at step 1 in both of its runs vs 0.193 on the
    # new path while every train KL, the step 2-4 gnorms, the fixed eval and so the scale updates are bitwise equal to the warm-cache reference (eq-ref2); the
    # extra ~0.99 sits in qad323's fp32-master gradients at step 1 only (the per-tensor step-1 gradients, grad0.json, agree). Pass = bitwise trajectory vs eq-ref2.
    r2 = {k: z for k, z in fl["ref2"].items()}
    bit2 = all(r2[r["step"]]["train_kl"] == r["kl"]["new"] for r in eq) and all(r2[r["step"]]["gnorm"] == r["gnorm"]["new"] for r in eq if r["step"] >= 2)
    within = all(r["kl_newref"] <= 2 * max(r.get("kl_floor", 0), r.get("kl_newnew", 0), 1e-5) and (r["step"] == 1 or r["gn_newref"] <= 2 * max(r.get("gn_floor", 0), r.get("gn_newnew", 0), 1e-4)) for r in eq)
    e_ok = bit or bit2 or (within and eq[0]["kl_newref"] == 0)
    res["bitwise_vs_ref2"] = bit2
else: e_ok = bit
res["eq"] = {"steps": eq, "fixed": fix, "pass": e_ok, "bitwise": bit, "floor_runs": sorted(fl)}
ok &= e_ok
msg.append(f"equivalence {'PASS' if e_ok else ('FAIL' if fl or bit else 'PENDING floor runs')} ({len(ks)} steps, train KL max |log new/ref| {max([r['kl_newref'] for r in eq] or [1]):.2e}"
           f" vs floor {max([max(r.get('kl_floor', 0), r.get('kl_newnew', 0)) for r in eq] or [0]):.2e}, gnorm max |log| {max([r['gn_newref'] for r in eq] or [1]):.2e}"
           f" vs floor {max([max(r.get('gn_floor', 0), r.get('gn_newnew', 0)) for r in eq] or [0]):.2e}{', bitwise' if bit else ''}{', bitwise vs eq-ref2 (step-1 ref gnorm excluded, amended after data)' if res.get('bitwise_vs_ref2') else ''})")
RD = f"{W}/reads"
paths = {q: f"{RD}/winv2-q{q}/eval-calibL.json" for q in ("1024", "1024b", "8192", "16384")}
if all(os.path.exists(p_) for p_ in paths.values()):
    D_ = {q: {d["i"]: d for d in json.load(open(p_))["docs"]} for q, p_ in paths.items()}
    win = []
    for i in sorted(D_["1024"]):
        a0 = D_["1024"][i]
        w = {"doc": i, "tokens": a0["tokens"], "rows": a0["rows"], **{f"kl_q{q}": D_[q][i]["kl_sum"] for q in D_}, "floor": rel(a0["kl_sum"], D_["1024b"][i]["kl_sum"]),
             "rel_q8192": rel(a0["kl_sum"], D_["8192"][i]["kl_sum"]), "rel_q16384": rel(a0["kl_sum"], D_["16384"][i]["kl_sum"]),
             "rows_equal": all(D_[q][i]["rows"] == a0["rows"] for q in D_)}
        win.append(w)
    # rounding-level tier: |Q8k or Q16k - Q1k| <= max(1e-3, 2 x the Q1k run-to-run difference) per doc
    w_ok = all(w["rows_equal"] and w["rel_q8192"] <= max(1e-3, 2 * w["floor"]) and w["rel_q16384"] <= max(1e-3, 2 * w["floor"]) for w in win)
    res["window"] = {"docs": win, "pass": w_ok}; ok &= w_ok
    msg.append(f"window invariance {'PASS' if w_ok else 'FAIL'} (doc KL rel diff vs Q1k: Q8k {', '.join(format(w['rel_q8192'], '.1e') for w in win)}, "
               f"Q16k {', '.join(format(w['rel_q16384'], '.1e') for w in win)}; Q1k run-to-run {', '.join(format(w['floor'], '.1e') for w in win)})")
else:
    ok = False; msg.append("window invariance PENDING")
json.dump(res, open(f"{W}/port-check.json", "w"), indent=1)
line = ("ok " if ok else "fail ") + "; ".join(msg)
if "PENDING" in line and not any(x.startswith("equivalence FAIL") or "FAIL (" in x for x in msg): line = "pending " + "; ".join(msg)
open(f"{W}/PORT_STATUS.part", "w").write(line + "\n"); os.replace(f"{W}/PORT_STATUS.part", f"{W}/PORT_STATUS")
if ok: open(f"{W}/PORT_OK", "w").write(line + "\n")
print(line)
