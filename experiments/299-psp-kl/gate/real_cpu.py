#!/usr/bin/env python3
"""real_cpu.py DUMP.npz OUT.npz -- CPU psp (w294 btlib, float) on the arrays of a real quantizer call (psp_hook PSP_DUMP: x tiles in trellis order, V per tile, K)"""
import sys, numpy as np
sys.path.insert(0, ".")
import btlib, cbgen, cpu_ref
d = np.load(sys.argv[1]); x, V, K = d["x"], d["V"], float(d["K"])
q = cpu_ref.cpu_encode(x, V, K)
qs = btlib.table("mad", 16)[1]
np.savez(sys.argv[2], x=x, V=V, K=K, q_cpu=q, qs=qs); print("cpu", sys.argv[1], len(x), "tiles")
