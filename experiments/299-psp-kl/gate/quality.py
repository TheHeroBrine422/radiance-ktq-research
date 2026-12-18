#!/usr/bin/env python3
"""quality.py IN.npz GPUHALF.npz [GPUPLAIN.npz] -- the block-LDLQ loss sum_oc |(x - q)[oc, pi] V|^2 of the CPU psp codes (float), the GPU psp codes (half arithmetic, fp16 pend) and,
if given, the plain (V = I) GPU codes, per tile; ratios of the means."""
import sys, numpy as np
sys.path.insert(0, ".")
import btlib
d = np.load(sys.argv[1]); g = np.load(sys.argv[2])
seq = btlib.order("tc")[0]; pi = btlib.PI_TC
x, V = d["x"], d["V"]
def loss(q):
    n = len(x); L = np.zeros(n)
    for t in range(n):
        e = np.zeros(256); e[seq] = (x[t] - q[t])              # proxy-tile order: [oc, ir]
        E = e.reshape(16, 16)[:, pi]                            # (out channel, position in visiting order)
        L[t] = np.sum((E @ V[t].astype(np.float64)) ** 2)
    return L
lc, lg = loss(d["q_cpu"]), loss(g["vals"])
print(f"tiles {len(x)}  K {float(d['K'])}  loss mean: cpu-psp {lc.mean():.4f}  gpu-psp-half {lg.mean():.4f}  ratio gpu/cpu {lg.mean() / lc.mean():.5f}")
if len(sys.argv) > 3:
    lp = loss(np.load(sys.argv[3])["vals"]); print(f"   plain (V=I) {lp.mean():.4f}   psp/plain cpu {lc.mean() / lp.mean():.4f} gpu {lg.mean() / lp.mean():.4f}")
