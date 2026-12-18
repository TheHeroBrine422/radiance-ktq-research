#!/usr/bin/env python3
"""exp_plain0.py DUMP.npz ... -- psp with a plain (V = I) first (free, tail-biting start search) pass vs the full psp (both passes) vs plain: block-LDLQ loss of each, on the arrays of cpu_ref /
real_cpu (x, V, K). Uses ../psp_exp (the kernel with a runtime plain0 flag)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "psp_exp")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3psp, btlib
seq = btlib.order("tc")[0]; pi = btlib.PI_TC
enc = exl3psp.Encoder("cuda:0", half_mode=True)
def loss(x, V, q):
    L = np.zeros(len(x))
    for t in range(len(x)):
        e = np.zeros(256); e[seq] = x[t] - q[t]; E = e.reshape(16, 16)[:, pi]; L[t] = np.sum((E @ V[t].astype(np.float64)) ** 2)
    return L
for f in sys.argv[1:]:
    d = np.load(f); x, V, K = d["x"], d["V"], float(d["K"])
    t = torch.from_numpy(x).cuda(); Vt = torch.from_numpy(V).cuda(); I = torch.eye(16).expand(len(x), 16, 16).contiguous().cuda()
    full = enc.encode(t, Vt, K)[0].cpu().numpy(); p0 = enc.encode(t, Vt, K, 1)[0].cpu().numpy(); pl = enc.encode(t, I, K)[0].cpu().numpy()
    lf, l0, lp = loss(x, V, full).mean(), loss(x, V, p0).mean(), loss(x, V, pl).mean()
    print(f"{os.path.basename(f):38s} K{K:<6g} n{len(x):3d}  loss full-psp {lf:.4f}  psp-after-plain-pass1 {l0:.4f} ({l0 / lf:.4f} of full)  plain {lp:.4f}  (psp gain: full {lf / lp:.4f}, plain-pass1 {l0 / lp:.4f})")
