#!/usr/bin/env python3
"""make_global.py LUTDIR OUTDIR -- w359's global Gaussian Lloyd tables (lut.b12.K{2,2.5,3,4}.L16.lut) -> npz (q8, step) for run365 (TAB_IN)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tab365
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
for k in tab365.GLOBAL_KS:
    ks = ("%g" % k)
    q8, step = tab365.global_table(f"{src}/lut.b12.K{ks}.L16.lut")
    np.savez(f"{dst}/global.K{ks}.npz", q8=q8, step=step)
    v = tab365.values(q8, step)
    print(f"K{ks}: step {step:.6g}  q range {q8.min()}..{q8.max()}  state sd {v[tab365.IDX].std():.4f}  state mean {v[tab365.IDX].mean():.5f}  distinct {len(set(q8.tolist()))}")
