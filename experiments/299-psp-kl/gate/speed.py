#!/usr/bin/env python3
"""speed.py MODE K N [maxgb] -- psp kernel tiles/s on N random tiles (V = random upper triangular)"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "psp"))
import exl3psp
mode, K, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); gb = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
enc = exl3psp.Encoder("cuda:0", half_mode=(mode == "half"), max_scratch_gb=gb)
g = torch.Generator(device="cuda").manual_seed(1)
x = torch.randn((N, 256), device="cuda", generator=g) * 0.95
V = torch.triu(torch.randn((N, 16, 16), device="cuda", generator=g) * 0.35, 1) + torch.diag_embed(1 + 0.3 * torch.rand((N, 16), device="cuda", generator=g))
enc.encode(x[:16], V[:16], K); torch.cuda.synchronize()
t0 = time.time(); enc.encode(x, V, K); torch.cuda.synchronize(); dt = time.time() - t0
print(f"{mode} K{K} N{N}: {dt:.2f} s, {N / dt:.0f} tiles/s, {1000 * dt / N:.2f} ms/tile")
