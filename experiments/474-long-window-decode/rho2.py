#!/usr/bin/env python3
"""rho2.py HOUT_DIR MODEL_DIR -- how much the output feedback moves the next tile of the same input row under two-sided LDLQ (ktquant HoutBlocks::make): variance of the shift
of tile c's target from the errors of the tile coded just before it (rho1), from all seven (rho7), relative to the coding error. sv is approximated by a weight row's rms."""
import sys, glob, json, numpy as np
from safetensors import safe_open
hd, md = sys.argv[1:3]; idx = json.load(open(glob.glob(md + "/*.index.json")[0]))["weight_map"]; fs = sorted(glob.glob(hd + "/**/*.safetensors", recursive=True))
bits = np.array([[bin((x ^ y)).count("1") * 0 + (x ^ y) for y in range(128)] for x in range(128)]); W = np.array([[(-1) ** bin(z & j).count("1") for j in range(128)] for z in range(128)], float)
def one(name, h):
    f = idx.get(name + ".weight") or idx.get(name)
    if f is None: return None
    import torch
    with safe_open(f"{md}/{f}", "pt") as s: w = s.get_tensor(name + ".weight" if name + ".weight" in idx else name).float()
    if w.shape[0] != h.size or h.size % 128: return None
    d = h * (w.pow(2).mean(1).numpy().astype(float)); d = d / d.mean(); r1, r7 = [], []
    for g in range(0, h.size, 128):
        H = (W @ d[g:g + 128] / 128)[bits] + 0.01 * np.eye(128); L = np.linalg.cholesky(H); Lb = L.copy()
        for m in range(0, 128, 16): Lb[:, m:m + 16] = L[:, m:m + 16] @ np.linalg.inv(L[m:m + 16, m:m + 16])
        # e[16 (c + 1) ..] shifts tile c through Lb[rows of c + 1][cols of c]
        r1.append(np.mean([(Lb[16 * c + 16:16 * c + 32, 16 * c:16 * c + 16] ** 2).sum() / 16 for c in range(7)])); r7.append(np.mean([(Lb[16 * c + 16:, 16 * c:16 * c + 16] ** 2).sum() / 16 for c in range(7)]))
    return np.mean(r1), np.median(r1), np.mean(r7), d.std()
n = 0
for f in fs:
    with safe_open(f, "np") as s: K = list(s.keys()); T = {k: s.get_tensor(k) for k in K} if len(K) < 2000 else {}
    if n == 0: print("file", f, K[:4], {k: T[k].shape for k in K[:4]})
    import os
    for k, v in T.items():
        nm = k if k in idx or k + ".weight" in idx else os.path.basename(f)[:-12]
        if v.ndim != 1: continue
        r = one(nm, v.astype(float))
        if r: print(f"{nm:60s} n {v.size:6d} rho2(next) mean {r[0]:.3f} median {r[1]:.3f}  all {r[2]:.3f}  cv {r[3]:.2f}", flush=True); n += 1
    if n >= int(sys.argv[3]): break
