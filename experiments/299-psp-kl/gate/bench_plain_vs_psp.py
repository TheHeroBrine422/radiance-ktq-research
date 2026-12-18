#!/usr/bin/env python3
"""bench_plain_vs_psp.py -- tiles/s of the production tile encoder (qtf2 / exl3hash via rxq.engine.setup, batch 768) and of the psp kernel (HALF, fp16 pend, 3 GB scratch) on the same
random tiles per K; run on an idle card."""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "psp"))
from rxq import engine, config as C
import exl3psp
cfg = C.load(None); dev = torch.device("cuda", 0)
Q = engine.setup(dev, codebook="mad", qtf2=True, drift="measured", block_trace=False, tile_cd=C.tile_cd(cfg), block_order=C.block_order(cfg), mad=C.mad_params(cfg))
enc = exl3psp.Encoder("cuda:0", half_mode=True, max_scratch_gb=3.0)
N = 768
g = torch.Generator(device="cuda").manual_seed(1)
x = (torch.randn((N, 256), device="cuda", generator=g) * 0.95).contiguous()
V = torch.triu(torch.randn((N, 16, 16), device="cuda", generator=g) * 0.1, 1) + torch.eye(16, device="cuda").expand(N, 16, 16)
def timeit(f, reps=3):
    f(); torch.cuda.synchronize(); best = 1e9
    for _ in range(reps):
        t0 = time.time(); f(); torch.cuda.synchronize(); best = min(best, time.time() - t0)
    return best
for K in (2.0, 2.5, 3.0, 4.0):
    qa = {"K": K if not float(K).is_integer() else int(K), "mul1": True, "devices": [0], "device_ratios": None}
    tp = timeit(lambda: Q.quantize_tiles_multigpu(x, qa)); ts = timeit(lambda: enc.encode(x, V, K))
    print(f"K{K}: plain {N / tp:9.0f} tiles/s ({1000 * tp / N:.4f} ms/tile)   psp {N / ts:7.0f} tiles/s ({1000 * ts / N:.3f} ms/tile)   x{ts / tp:.0f}", flush=True)
