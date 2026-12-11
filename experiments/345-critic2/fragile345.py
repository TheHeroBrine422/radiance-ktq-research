#!/usr/bin/env python3
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""fragile345.py OUT.json (w345 X0.3, box2 CPU) -- which document tags predict FTR's per-doc harm (critic MISSED M19)? Pooled over the FTR levels read on F2-CX A /
F2-XC A / LC-A (python reads vs shipped base2.50 of w343): y = log(arm / shipped) per (doc, arm); tags per doc from the pool corpus: chat (has assistant turns),
thinking on (a non-empty <think> block in an assistant turn), assistant turns (log2(1 + n)), tool-call template (tool / function markers), pool. OLS of y on the
tags + arm fixed effects; 90 % CI by a document bootstrap (2,000). Also the same on the chat docs only (thinking vs turns). Decision rule (critic): if the thinking
(template) effect >= the turns effect, w344's stratum and the monitor need a thinking-on control."""
import json, os, re, sys
import numpy as np
P = {"f2cxA": ("/data/q27/pools338/cx/corpus.jsonl", "/data/q27/pools314b/f2cxA.json"), "f2xcA": ("/data/q27/pools338/xc/corpus.jsonl", "/data/q27/pools314b/f2xcA.json"),
     "lcA": ("/data/q27/pools335/lc/corpus.jsonl", "/data/q27/w335/halves/lcA.json")}
ARMS = {"ctl8k": "/data/q27/w343/reads/ctl8k", "A8": "/data/q27/w343/reads/A8", "C8": "/data/q27/w343/reads/C8", "r01": "/data/q27/w339/reads/r01", "r02": "/data/q27/w339/reads/r02",
        "sp4-refit": "/data/q27/w340/reads/e5-sp4", "sp8": "/data/q27/w340/reads/e5-sp8", "lr25": "/data/q27/w339/reads/lr2.5e-5", "lr25lc": "/data/q27/w339/reads/lr2.5e-5-lc",
        "lr50": "/data/q27/w339/reads/lr5e-5"}
BASE = "/data/q27/w343/reads/base2.50"


def rd(d, s):
    p = f"{d}/eval-{s}.json"
    return {x["i"]: x["kl_sum"] for x in json.load(open(p))["docs"] if x["rows"] > 0} if os.path.exists(p) else None


TH = re.compile(r"<think>\s*(\S)", re.S)
rows, X, docid = [], [], []
arms_used = {}
for s, (corp, half) in P.items():
    L = open(corp).read().rstrip("\n").split("\n"); B = rd(BASE, s)
    for an, ad in ARMS.items():
        R = rd(ad, s)
        if R is None: continue
        arms_used.setdefault(an, []).append(s)
        for i in sorted(set(B) & set(R)):
            d = json.loads(L[i]); t = d.get("prompt", ""); n = t.count("<|im_start|>assistant")
            chat = n > 0; think = bool(chat and any(TH.match(seg) for seg in t.split("<|im_start|>assistant")[1:]))
            tool = chat and any(m in t for m in ("<tool_call>", "<tools>", "\"function\"", "tool_response"))
            rows.append(float(np.log(R[i] / B[i]))); docid.append(f"{s}:{i}")
            X.append({"chat": float(chat), "think": float(think), "turns": float(np.log2(1 + n)), "tool": float(tool), "pool_" + s: 1.0, "arm_" + an: 1.0})
cols = ["chat", "think", "turns", "tool"] + sorted({k for x in X for k in x if k.startswith(("pool_", "arm_"))})[1:]
cols = [c for c in cols if not c.startswith("pool_")] + sorted({k for x in X for k in x if k.startswith("pool_")})[1:]
M = np.array([[1.0] + [x.get(c, 0.0) for c in cols] for x in X]); y = np.array(rows); names = ["const"] + cols
docs = sorted(set(docid)); di = {d: k for k, d in enumerate(docs)}; dix = np.array([di[d] for d in docid])
groups = [np.where(dix == k)[0] for k in range(len(docs))]


def fit(ix): return np.linalg.lstsq(M[ix], y[ix], rcond=None)[0]


b0 = fit(np.arange(len(y))); rng = np.random.default_rng(0); bs = []
for _ in range(2000):
    pick = rng.integers(0, len(docs), len(docs)); ix = np.concatenate([groups[k] for k in pick]); bs.append(fit(ix))
bs = np.array(bs)
out = {"n_rows": len(y), "n_docs": len(docs), "arms": arms_used, "coef": {n: [round(float(b0[k]), 4), round(float(np.percentile(bs[:, k], 5)), 4), round(float(np.percentile(bs[:, k], 95)), 4)] for k, n in enumerate(names) if not n.startswith("arm_")}}
ch = M[:, names.index("chat")] > 0
out["chat_docs"] = {"n_docs": len({d for d, c in zip(docid, ch) if c}), "think_share": round(float(M[ch, names.index("think")].mean()), 3),
                    "mean_log_harm_think_on": round(float(y[ch & (M[:, names.index("think")] > 0)].mean()), 4) if (ch & (M[:, names.index("think")] > 0)).any() else None,
                    "mean_log_harm_think_off": round(float(y[ch & (M[:, names.index("think")] == 0)].mean()), 4)}
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1], "w"), indent=1)
