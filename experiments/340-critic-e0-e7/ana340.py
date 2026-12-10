#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""ana340.py (w340; CPU, seconds) -> /data/q27/w340/ana.json + ana.md: every comparison of the critic's E2 / E4 / E5 / E7 whose two reads exist.

Statistics (common-1210 / the critic's §3 rules): paired per-document Hodges-Lehmann ratio of KL sums on scored rows + 90 % document bootstrap CI (robust_paired.compare),
the tail guard (robust_paired.tail_guard), > 1.5x / > 2x document counts; for LC-A also the mean per-document log ratio with a 90 % document-bootstrap CI (the critic's
"LC-A log-harm" = mean log ratio vs shipped over the panel's documents). Half B is never read: only the f2cxA / f2xcA / lcA half-A sets exist in these reads.
Missing reads are listed as pending."""
import json, os, sys
import numpy as np

Q = "/data/q27"; R = f"{Q}/w340/reads"
sys.path.insert(0, f"{Q}/w323/code/experiments/323-break-queue"); import robust_paired as rp  # noqa: E402
B25 = {"f2cxA": f"{Q}/w338/reads/base2.50", "f2xcA": f"{Q}/w338/reads/base2.50", "lcA": f"{Q}/w335/reads/s0-base2.50"}
B40 = {"f2cxA": f"{R}/base4.00", "f2xcA": f"{R}/base4.00"}
FULL_LC = {"out44-full": f"{Q}/w335/reads/s0-out44-rq", "stk-full": f"{Q}/w335/reads/s0-S-down44-up44-rq"}


def path(arm, s):
    if s == "lcA" and arm in FULL_LC: return f"{FULL_LC[arm]}/eval-lcA.json"
    return f"{R}/{arm}/eval-{s}.json"


def docs(p):
    if not os.path.exists(p): return None
    return {x["i"]: (x["kl_sum"], x["rows"]) for x in json.load(open(p))["docs"] if x["rows"] > 0}


def cmp(pa, pb):
    a, b = docs(pa), docs(pb)
    if a is None or b is None: return None
    ks = sorted(set(a) & set(b)); A = np.array([a[k][0] for k in ks]); B = np.array([b[k][0] for k in ks]); N = np.array([a[k][1] for k in ks])
    c = rp.compare(A, B, N); fired, g = rp.tail_guard(A, B); L = np.log(B / A)
    rng = np.random.default_rng(340); bs = np.array([L[rng.integers(0, len(L), len(L))].mean() for _ in range(4000)])
    return {"docs": len(ks), "hl": c["ratio"], "ci": list(c["ci"]), "rom": float(B.sum() / A.sum()), "mean_log": float(L.mean()),
            "mean_log_ci": [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))], "gt1.5": int((B / A > 1.5).sum()), "gt2": int((B / A > 2).sum()),
            "worse": int((B > A).sum()), "guard": bool(fired), "guard_reasons": g["reasons"]}


C = []   # (experiment, name, reference path, arm path)
for s in ("f2cxA", "f2xcA"):
    C.append(("E4", f"v11-r01 vs v11 [{s}]", path("v11-2.50", s), path("v11-r01", s)))
    C.append(("E4", f"v11 vs shipped [{s}]", f"{B25[s]}/eval-{s}.json", path("v11-2.50", s)))
    C.append(("E4", f"v11-r01 vs shipped [{s}]", f"{B25[s]}/eval-{s}.json", path("v11-r01", s)))
for arm in ("out44-full", "out44-rank1", "out44-rank16", "out44-a05", "stk-full", "stk-rank16", "stk-a05", "e5-sp4", "e5-sp8"):
    for s in ("f2cxA", "f2xcA", "lcA"):
        C.append(("E5" if arm.startswith("e5") else "E2", f"{arm} vs shipped [{s}]", f"{B25[s]}/eval-{s}.json", path(arm, s)))
for arm in ("k4-out44-rq", "k4-down12-rq", "free-out44-4.00"):
    for s in ("f2cxA", "f2xcA"):
        C.append(("E7", f"{arm} vs base4.00 [{s}]", f"{B40[s]}/eval-{s}.json", path(arm, s)))
for s in ("f2cxA", "f2xcA"):
    C.append(("E7", f"free-out44-4.00 vs k4-out44 [{s}]", path("k4-out44-rq", s), path("free-out44-4.00", s)))

out, pend = [], []
for e, n, pa, pb in C:
    if not (os.path.exists(pa) and os.path.exists(pb)):
        optional = n.endswith("[f2xcA]") and (e == "E2" or "e5-sp4" in n)       # F2-XC A of E2 winners / N-sp4: not planned up front
        if not optional: pend.append(n)
        continue
    out.append(dict(exp=e, name=n, ref=pa.replace(Q + "/", ""), arm=pb.replace(Q + "/", ""), **cmp(pa, pb)))
by = {o["name"]: o for o in out}


def share(v, ref, s):
    a, b = by.get(f"{v} vs shipped [{s}]"), by.get(f"{ref} vs shipped [{s}]")
    return None if not (a and b) else float(np.log(a["hl"]) / np.log(b["hl"]))


sh = {}
for v, ref in (("out44-rank1", "out44-full"), ("out44-rank16", "out44-full"), ("out44-a05", "out44-full"), ("stk-rank16", "stk-full"), ("stk-a05", "stk-full")):
    g = share(v, ref, "f2cxA"); la, lb = by.get(f"{v} vs shipped [lcA]"), by.get(f"{ref} vs shipped [lcA]")
    sh[v] = {"f2cx_log_gain_share": g, "lc_log_harm_cut": None if not (la and lb) else float(1 - la["mean_log"] / lb["mean_log"]),
             "lc_mean_log": la and la["mean_log"], "lc_mean_log_ref": lb and lb["mean_log"]}
# E2 pass rules (critic, written before): (i) out44 rank16 keeps >= 80 % of full's F2-CX A log-gain (+ rank1 >= 70 % -> "bias-like");
# (ii) a stack arm (rank16 or a05) cuts LC-A log-harm by >= 40 % while keeping >= 80 % of the stack's F2-CX A log-gain. Winners get one F2-XC A confirm (their full arm too).
g = lambda v, k: (sh.get(v) or {}).get(k)
e2 = {"i_rank16": g("out44-rank16", "f2cx_log_gain_share") is not None and g("out44-rank16", "f2cx_log_gain_share") >= 0.8,
      "i_rank1_bias_like": g("out44-rank1", "f2cx_log_gain_share") is not None and g("out44-rank1", "f2cx_log_gain_share") >= 0.7}
for v in ("stk-rank16", "stk-a05"):
    e2[f"ii_{v}"] = (g(v, "lc_log_harm_cut") is not None and g(v, "f2cx_log_gain_share") is not None and g(v, "lc_log_harm_cut") >= 0.4
                     and g(v, "f2cx_log_gain_share") >= 0.8)
win = (["out44-rank16"] if e2["i_rank16"] else []) + (["out44-rank1"] if e2["i_rank16"] and e2["i_rank1_bias_like"] else []) + \
      [v for v in ("stk-rank16", "stk-a05") if e2[f"ii_{v}"]]
e2["winners"] = win + sorted({"out44-full" if w.startswith("out44") else "stk-full" for w in win})
e5 = {}
a, b = by.get("e5-sp4 vs shipped [f2cxA]"), by.get("e5-sp8 vs shipped [f2cxA]")
if a and b: e5["s_density"] = float(np.log(a["hl"]) / np.log(b["hl"]))
json.dump({"comparisons": out, "shares": sh, "e2": e2, "e5": e5, "pending": pend}, open(f"{Q}/w340/ana.json", "w"), indent=1)
with open(f"{Q}/w340/ana.md", "w") as f:
    f.write("| exp | comparison | docs | HL [90 % CI] | ratio of means | mean log ratio [90 % CI] | worse | > 1.5x / > 2x | guard |\n|---|---|---|---|---|---|---|---|---|\n")
    for o in out:
        f.write(f"| {o['exp']} | {o['name']} | {o['docs']} | {o['hl']:.4f} [{o['ci'][0]:.4f}, {o['ci'][1]:.4f}] | {o['rom']:.4f} | {o['mean_log']:+.4f} "
                f"[{o['mean_log_ci'][0]:+.4f}, {o['mean_log_ci'][1]:+.4f}] | {o['worse']} | {o['gt1.5']} / {o['gt2']} | {int(o['guard'])} |\n")
    f.write("\nshares: " + json.dumps(sh) + "\n\ne2: " + json.dumps(e2) + "\n\ne5: " + json.dumps(e5) + "\n\npending: " + ", ".join(pend) + "\n")
print(open(f"{Q}/w340/ana.md").read())
