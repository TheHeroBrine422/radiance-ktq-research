#!/usr/bin/env python3
import sys, numpy as np
d = np.load(sys.argv[1]); g = np.load(sys.argv[2])
qs = np.float32(d["qs"]); cq = np.rint(d["q_cpu"] / float(qs)).astype(np.int64)
gq = g["q"].astype(np.int64)
same = (cq == gq).all(axis=1)
print(f"tiles identical: {same.sum()} / {len(same)}; elementwise {(cq == gq).mean():.6f}")
if not same.all(): print("first differing tiles", np.where(~same)[0][:10])
sys.exit(0 if same.all() else 1)
