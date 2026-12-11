#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""overlap345.py OUT.json (w345 X0.1, box2 CPU) -- do FTR's and V1.1's per-document gains overlap? Per pool (F2-CX A, F2-XC A, LC-A): per-doc log ratios
x = log(ctl8k / shipped) (sp4 FTR, refit-off) and y = log(V1.1 / shipped) (python reads, w343), Spearman rho with a 90 % document bootstrap CI, and the
mean log ratio by source family (chat / tool-call vs plain text, from the golden's kld.json `source`). Critic's pre-registered prediction rule (X0.1):
rho >= 0.6, or FTR's gain concentrated in chat / tools -> predict HFV ~ HC; rho <= 0.3 with FTR's gain on plain text -> predict that FTR stacks."""
import json, sys
import numpy as np
R = "/data/q27/w343/reads"
GOLD = {"f2cxA": "/data/q27/pools338/cx/golden", "f2xcA": "/data/q27/pools338/xc/golden", "lcA": "/data/q27/pools335/lc/golden"}
CHAT = ("wildchat", "oasst", "glaive", "hermes", "when2call", "smoltalk", "lmsys", "chat", "fc", "agent", "swe", "tool", "sharegpt", "ultrachat")


def docs(d, s): return {x["i"]: x["kl_sum"] for x in json.load(open(f"{R}/{d}/eval-{s}.json"))["docs"] if x["rows"] > 0}


def rank(v): r = np.empty(len(v)); r[np.argsort(v, kind="stable")] = np.arange(len(v)); return r


def spear(x, y): return float(np.corrcoef(rank(x), rank(y))[0, 1])


out = {}
for s, g in GOLD.items():
    B, F, V = docs("base2.50", s), docs("ctl8k", s), docs("v11", s)
    ks = sorted(set(B) & set(F) & set(V)); src = [json.load(open(f"{g}/kld.json"))["docs"][k].get("source", "?") for k in ks]
    x = np.log(np.array([F[k] / B[k] for k in ks])); y = np.log(np.array([V[k] / B[k] for k in ks]))
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        ix = rng.integers(0, len(ks), len(ks)); bs.append(spear(x[ix], y[ix]))
    chat = np.array([any(c in z.lower() for c in CHAT) for z in src])
    fam = {}
    for nm, m in (("chat_tools", chat), ("plain", ~chat)):
        if m.sum(): fam[nm] = {"docs": int(m.sum()), "ftr_mean_log": float(x[m].mean()), "v11_mean_log": float(y[m].mean()), "rho": spear(x[m], y[m]) if m.sum() > 3 else None}
    bysrc = {}
    for z in sorted(set(src)):
        m = np.array([q == z for q in src])
        if m.sum() >= 3: bysrc[z] = [int(m.sum()), round(float(x[m].mean()), 4), round(float(y[m].mean()), 4)]
    out[s] = {"docs": len(ks), "rho": spear(x, y), "rho_ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], "ftr_mean_log": float(x.mean()),
              "v11_mean_log": float(y.mean()), "families": fam, "by_source_n_ftr_v11": bysrc}
    print(s, json.dumps({k: v for k, v in out[s].items() if k != "by_source_n_ftr_v11"}))
json.dump(out, open(sys.argv[1], "w"), indent=1)
