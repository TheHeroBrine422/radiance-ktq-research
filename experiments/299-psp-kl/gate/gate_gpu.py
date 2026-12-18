#!/usr/bin/env python3
"""gate_gpu.py IN.npz OUT.npz [half] -- the GPU psp kernel on the arrays of cpu_ref.py. FLOAT mode (default): the CPU kernel's arithmetic, codes must equal q_cpu;
'half': qtf2's arithmetic (codes differ from the float CPU search by half-precision ties, reported)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "psp"))
import exl3psp

d = np.load(sys.argv[1]); mode = sys.argv[3] if len(sys.argv) > 3 else "float"
x, V, K, qs = d["x"], d["V"], float(d["K"]), np.float32(d["qs"])
enc = exl3psp.Encoder("cuda:0", half_mode=(mode == "half"))
if mode == "half":
    tiles, VV = x, V
else:
    tiles = (x.astype(np.float64) / float(qs)).astype(np.float32); VV = (V * qs).astype(np.float32)
import time
t = torch.from_numpy(tiles).cuda(); v = torch.from_numpy(VV).cuda()
vals, idx = enc.encode(t, v, K); torch.cuda.synchronize()
t0 = time.time(); vals, idx = enc.encode(t, v, K); torch.cuda.synchronize(); dt = time.time() - t0
idx = idx.cpu().numpy().astype(np.uint16); vals = vals.cpu().numpy()
q8 = exl3psp.hash_values(0xd0474b, 0x2545F491)[1]
np.savez(sys.argv[2], idx=idx, vals=vals, q=q8[idx].astype(np.int8), sec=dt)
print("gpu", sys.argv[2], mode, K, len(x), "tiles", round(dt * 1000, 1), "ms")
