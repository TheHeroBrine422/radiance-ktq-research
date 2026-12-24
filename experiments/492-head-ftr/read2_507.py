#!/usr/bin/env python3
"""read2_507.py CACHEDIR OUT.json ARM:WHICH [...] (box2, one card) -- RULE-s4 part 2: one read of the second slice (slice2-s4.json, unread
until now) for every arm that passed on the curve set, with its saved end weights (runs/ARM/end-WHICH.pt), against the bf16 head (= every arm's
step 0).  Exact KL, model mask.  Per arm: typical document (HL of per-document log ratios, 95 % document bootstrap), pooled ratio [95 %],
documents better, top-1 agreement (pp vs step 0), per-token KL p99 / p99.9 (step 0 vs end), pooled ratio by kind."""
import json, sys
import numpy as np, torch
import ftr507 as T
from data507 import load
D, OUT, *ARMS = sys.argv[1:]; T.WT = T.bf16_head(); rs = load(f"cache:{D}:slice2").pin(); W0 = T.WT
def hl(x): i, j = np.triu_indices(len(x)); return float(np.median((x[i] + x[j]) / 2))
def head(a):
    arm, w = a.split(":"); M = torch.load(f"../runs/{arm}/end-{w}.pt").to(T.dev)
    return (W0, M[0].float().exp(), M[1].float()) if json.load(open(f"../runs/{arm}/config.json")).get("param") == "gainbias" else M
(k0,), (t0,) = T.eval_heads([W0], rs, top1=True); n = np.bincount(rs.doc, minlength=rs.ndoc); s0 = np.bincount(rs.doc, k0.astype(np.float64), rs.ndoc); ok = n > 0
bi = np.random.default_rng(0).integers(0, ok.sum(), (1000, ok.sum())); ty = np.array(rs.kinds)
o = dict(rows=len(rs), docs=int(ok.sum()), step0=dict(kl=float(k0.mean()), top1=float(t0.mean()), p99=float(np.percentile(k0, 99)), p999=float(np.percentile(k0, 99.9))), arms={})
for a in ARMS:
    (k,), (t1,) = T.eval_heads([head(a)], rs, top1=True); s = np.bincount(rs.doc, k.astype(np.float64), rs.ndoc); lr = np.log(s[ok] / s0[ok])
    o["arms"][a] = dict(kl=float(k.mean()), pooled=float(s.sum() / s0.sum()), pooled_ci=np.percentile(s[ok][bi].sum(1) / s0[ok][bi].sum(1), [2.5, 97.5]).tolist(),
                        hl=float(np.exp(hl(lr))), hl_ci=np.exp(np.percentile([hl(lr[r]) for r in bi[:300]], [2.5, 97.5])).tolist(), better=int((lr < 0).sum()),
                        top1_pp=float(100 * (t1.mean() - t0.mean())), p99=float(np.percentile(k, 99)), p999=float(np.percentile(k, 99.9)),
                        by_kind={t: round(float(s[ty == t].sum() / s0[ty == t].sum()), 4) for t in sorted(set(rs.kinds))})
    r = o["arms"][a]; print(f"{a:22s} HL {r['hl']:.5f} [{r['hl_ci'][0]:.5f}, {r['hl_ci'][1]:.5f}] pooled {r['pooled']:.5f} [{r['pooled_ci'][0]:.5f}, {r['pooled_ci'][1]:.5f}] better {r['better']}/{o['docs']} top1 {r['top1_pp']:+.3f} pp p99 {r['p99']:.4f}/{o['step0']['p99']:.4f} p99.9 {r['p999']:.4f}/{o['step0']['p999']:.4f}", flush=True)
json.dump(o, open(OUT + ".part", "w"), indent=1); import os; os.replace(OUT + ".part", OUT)
