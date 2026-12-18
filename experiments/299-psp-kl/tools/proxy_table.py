#!/usr/bin/env python3
"""proxy_table.py OFF_LOG.jsonl PSP_LOG.jsonl -- per-tensor proxy error of the psp encode vs the plain re-encode (same job, same everything else): `proxy_err` (the stored
weights' error after the scale refit, original basis, the quantizer's own metric) and `proxy_err_2s` (two-sided, quantization domain, before the refit). Per family: geo-mean
ratio with a 90 % bootstrap CI over tensors, tensors better / total."""
import json, sys
import numpy as np
def load(p):
    d = {}
    for l in open(p):
        r = json.loads(l); d[r["key"]] = r
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
fam = lambda k: k.rsplit(".", 1)[-1].replace("q_proj", "attn_qg").replace("k_proj", "attn_k").replace("v_proj", "attn_v").replace("o_proj", "attn_output")
rows = []
for k in sorted(set(a) & set(b), key=lambda k: (fam(k), int(k.split(".layers.")[1].split(".")[0]))):
    rows.append((fam(k), k, a[k]["K"], b[k]["proxy_err"] / a[k]["proxy_err"], b[k].get("proxy_err_2s", np.nan) / a[k].get("proxy_err_2s", np.nan)))
rng = np.random.default_rng(0)
def agg(x):
    x = np.log(np.array(x)); m = np.exp(x.mean()); bs = [np.exp(x[rng.integers(0, len(x), len(x))].mean()) for _ in range(4000)]
    lo, hi = np.percentile(bs, [5, 95]); return m, lo, hi, int((x < 0).sum()), len(x)
print("family        n  proxy_err psp/plain geo [90% CI]  better   |  proxy_err_2s geo [90% CI]  better")
for f in ["attn_qg", "attn_k", "attn_v", "attn_output", "ALL"]:
    sel = [r for r in rows if f == "ALL" or r[0] == f]
    if not sel: continue
    m, lo, hi, nb, n = agg([r[3] for r in sel]); m2, lo2, hi2, nb2, _ = agg([r[4] for r in sel])
    print(f"{f:12s} {n:3d}  {m:.4f} [{lo:.4f}, {hi:.4f}]  {nb}/{n}   |  {m2:.4f} [{lo2:.4f}, {hi2:.4f}]  {nb2}/{n}")
print(json.dumps([{"family": r[0], "key": r[1], "K": r[2], "ratio": r[3], "ratio_2s": r[4]} for r in rows]))
