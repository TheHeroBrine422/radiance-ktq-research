#!/usr/bin/env python3
"""tiletime381.py VARIANT RATES N [REPS] -- tiles/s of our production tile search at N random Gaussian tiles per rate (device tensors, best of REPS after a warm
call; the rxq engine as `rxq quant` installs it, mad codebook). VARIANT v10 = qtf2 (tools/e3/exl3frac2, what production runs; integer K5+ is exllamav3's
stock kernel), old = qtf2 off (exl3frac's fractional kernel + exllamav3's stock integer kernel, i8 codebook: the pre-qtf2 structure; rxq's mad codebook needs qtf2). One JSON line a rate."""
import json, os, sys, time
import torch
from rxq import engine, config as C
variant, rates, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
cfg = C.load(None); mad = C.mad_params(cfg)
if variant == "v10": Q = engine.setup("cuda", codebook="mad", qtf2=True, drift="measured", mad=mad)
else: Q = engine.setup("cuda", codebook="i8", qtf2=False, drift="measured")      # the mad codebook needs qtf2 in rxq: the old structure runs with the i8 codebook
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.randn(N, 256, device="cuda", generator=g)
for r in rates.split(","):
    K = float(r); K = int(K) if K.is_integer() else K
    qa = {"K": K, "mul1": True, "devices": [0], "device_ratios": None}
    Q.quantize_tiles_multigpu(x.clone(), qa); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        xc = x.clone(); torch.cuda.synchronize(); t = time.perf_counter()
        Q.quantize_tiles_multigpu(xc, qa); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    print(json.dumps({"variant": variant, "K": r, "tiles": N, "best_s": round(min(ts), 5), "tiles_per_s": round(N / min(ts))}), flush=True)
