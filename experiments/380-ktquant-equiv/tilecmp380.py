#!/usr/bin/env python3
"""tilecmp380.py PREFIX RATES [--time] -- our production tile search (rxq engine: exl3hash mad + qtf2, as `rxq quant` installs it)
against `exl3v3_tool tiles --dump PREFIX` (ktquant) on the same tiles. PREFIX.x.f32 = the tiles; PREFIX.k<R>.q.f32 / .st.u16 =
ktquant's fp16-search output (values, states). One JSON line a rate: identical tiles, state diffs, value diffs, tiles/s."""
import json, os, sys, time
import numpy as np, torch
from rxq import engine, config as C
pre, rates = sys.argv[1], sys.argv[2]
cfg = C.load(None); mad = C.mad_params(cfg)
Q = engine.setup("cuda", codebook="mad", qtf2=True, drift="measured", mad=mad)
dev = torch.device("cuda", 0)
x = torch.from_numpy(np.fromfile(pre + ".x.f32", dtype=np.float32).reshape(-1, 256)).to(dev)
N = x.shape[0]; G = N - N // 16
xs = x.cpu().numpy()
for r in rates.split(","):
    K = float(r); K = int(K) if K.is_integer() else K
    qa = {"K": K, "mul1": True, "devices": [0], "device_ratios": None}
    q, i = Q.quantize_tiles_multigpu(x.clone(), qa); torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        xc = x.clone(); torch.cuda.synchronize(); t = time.time()
        Q.quantize_tiles_multigpu(xc, qa); torch.cuda.synchronize(); best = min(best, time.time() - t)
    oq = q.cpu().numpy(); oi = i.cpu().numpy().view(np.uint16)
    kq = np.fromfile(f"{pre}.k{r}.q.f32", dtype=np.float32).reshape(-1, 256)
    ks = np.fromfile(f"{pre}.k{r}.st.u16", dtype=np.uint16).reshape(-1, 256)
    same = (oi == ks).all(1); vsame = (oq == kq).all(1)
    ta = ((oq - xs) ** 2).sum(1); tb = ((kq - xs) ** 2).sum(1)
    print(json.dumps({"K": r, "tiles": N, "identical_state_tiles": int(same.sum()), "identical_value_tiles": int(vsame.sum()),
                      "state_diff": int((oi != ks).sum()), "value_diff": int((oq != kq).sum()),
                      "mse_ours": float(((oq[:G] - xs[:G]) ** 2).mean()), "mse_ktq": float(((kq[:G] - xs[:G]) ** 2).mean()),
                      "tiles_ktq_better": int((tb < ta).sum()), "tiles_ours_better": int((ta < tb).sum()),
                      "ours_tiles_per_s": round(N / best)}), flush=True)
