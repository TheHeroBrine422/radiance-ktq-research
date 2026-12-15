#!/usr/bin/env python3
"""sample.py -- w379's seeded routed-expert sample (seed 379): one layer drawn from each 5-layer band of 0-39 (8 layers), 6 experts each
(of 384), all three matrices -> stdout lines "LAYER EXPERT MAT" (144 jobs)."""
import numpy as np
rng = np.random.default_rng(379)
for band in range(8):
    layer = band * 5 + int(rng.integers(5))
    for e in sorted(rng.choice(384, 6, replace=False).tolist()):
        for mat in ("w1", "w3", "w2"): print(layer, e, mat)
