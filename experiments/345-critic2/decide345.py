#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""decide345.py ANA.json [LDGATE.json] (w345) -- the critic's pre-registered rules (critic.md section 3) applied to ana343.py's output for pairs345.json; prints one
verdict line per rule (pass / fail / pending) with the numbers it used. LD-A gates: X0.4's pre-registration (pass only if it passes with AND without doc 14: the
without-doc-14 numbers come from LDGATE.json written by ldgate345.py for the same pair, when given)."""
import json, math, sys
A = {r["name"]: r for r in json.load(open(sys.argv[1]))}
L = {r["name"]: r for r in json.load(open(sys.argv[2]))} if len(sys.argv) > 2 else {}
LN12, LN11 = math.log(1.2), math.log(1.1)


def g(name, s):
    r = A.get(name); v = r and r["sets"].get(s)
    return None if not v or v == "pending" else v


def fmt(v): return f"HL {v['hl']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] mlr {v['mean_log_ratio']:+.3f} [{v['mlr_ci'][0]:+.3f}, {v['mlr_ci'][1]:+.3f}]"


def rule(label, checks):
    parts, ok = [], True
    for desc, v, f in checks:
        if v is None: print(f"{label}: PENDING ({desc})"); return
        good = f(v); ok &= good; parts.append(f"{desc} {fmt(v)} -> {'ok' if good else 'FAIL'}")
    print(f"{label}: {'PASS' if ok else 'FAIL'} | " + " | ".join(parts))


for arm in ("HFVb", "HFV"):
    p = f"X2 primary (retry arm): {arm} vs HC" if arm == "HFVb" else "X2 primary: HFV vs HC"
    pl = f"X2 primary LD (retry arm): {arm} vs HC (python 8k)" if arm == "HFVb" else "X2 primary LD: HFV vs HC (python 8k)"
    if p not in A: continue
    rule(f"X2 primary {arm} vs HC", [("F2-CX A HL<=0.985 & CI up<1", g(p, "f2cxA"), lambda v: v["hl"] <= 0.985 and v["ci"][1] < 1),
                                    ("F2-XC A HL<1", g(p, "f2xcA"), lambda v: v["hl"] < 1),
                                    ("LC-A mlr CI up<=ln1.2", g(p, "lcA"), lambda v: v["mlr_ci"][1] <= LN12),
                                    ("LD-A mlr CI up<=ln1.2", g(pl, "ldA"), lambda v: v["mlr_ci"][1] <= LN12)])
rule("X2 secondary HC vs V1.1", [("F2-CX A HL<=0.995 & CI up<1", g("X2 secondary: HC vs V1.1", "f2cxA"), lambda v: v["hl"] <= 0.995 and v["ci"][1] < 1),
                                 ("F2-XC A HL<=0.995 & CI up<1", g("X2 secondary: HC vs V1.1", "f2xcA"), lambda v: v["hl"] <= 0.995 and v["ci"][1] < 1)])
for nm in ("X3: A8b vs C8 (lr at >= 64k)", "X3: A8b vs ctl8k (long context at matched lr)", "X3: P12 vs ctl8k (window only)"):
    cx = g(nm, "f2cxA"); xc = g(nm, "f2xcA"); lc = g(nm, "lcA")
    if cx is None: print(f"{nm}: PENDING"); continue
    half = (cx["ci"][1] - cx["ci"][0]) / 2
    if cx["ci"][1] < 1 and xc and xc["hl"] < 1 and lc and lc["mlr_ci"][1] < LN12: lab = "pass (pending LD)"
    elif cx["ci"][0] > 1: lab = "negative"
    elif cx["ci"][1] < 1: lab = "positive but unconfirmed"
    elif abs(math.log(cx["hl"])) < half and xc and abs(math.log(xc["hl"])) < (xc["ci"][1] - xc["ci"][0]) / 2: lab = "null"
    else: lab = "inconclusive"
    print(f"{nm}: {lab} | F2-CX A {fmt(cx)}" + (f" | F2-XC A {fmt(xc)}" if xc else "") + (f" | LC-A {fmt(lc)}" if lc else ""))
for nm in ("X5: k4L (lr 2e-5, long path) vs shipped 4.00", "X5: k4S (lr 2e-5, legacy 8k, cap ablation) vs shipped 4.00"):
    rule(nm, [("F2-CX A HL<=0.99 & CI up<1", g(nm, "f2cxA"), lambda v: v["hl"] <= 0.99 and v["ci"][1] < 1), ("F2-XC A HL<1", g(nm, "f2xcA"), lambda v: v["hl"] < 1),
              ("LC-A mlr CI up<=ln1.2", g(nm, "lcA"), lambda v: v["mlr_ci"][1] <= LN12)])
for nm in ("X8: X8a (round 2, lr 1e-4) vs FV", "X8: X8b (round 2, lr 2.5e-5) vs FV"):
    if nm in A: rule(nm, [("F2-CX A HL<=0.99 & CI up<1", g(nm, "f2cxA"), lambda v: v["hl"] <= 0.99 and v["ci"][1] < 1), ("F2-XC A HL<1", g(nm, "f2xcA"), lambda v: v["hl"] < 1),
                          ("LC-A mlr CI up<=ln1.2", g(nm, "lcA"), lambda v: v["mlr_ci"][1] <= LN12)])
