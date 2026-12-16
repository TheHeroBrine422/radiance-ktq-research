#!/usr/bin/env python3
"""ctrl380.py NOISE_REL -- python -m rxq quant ARGS ... with the regularised weight (after regularize + global scale) multiplied elementwise by
(1 + NOISE_REL * u), u uniform in [-1, 1] (fixed generator seed): NOISE_REL = 6e-8 is a half-ulp-sized float perturbation. The sensitivity control of w380:
how many tiles of a record change when only rounding-level noise enters before LDLQ (compare with ktquant's difference from our record)."""
import sys, torch
noise = float(sys.argv[1]); sys.argv = ["rxq"] + sys.argv[2:]
from rxq import engine
_setup = engine.setup
def setup(*a, **k):
    Q = _setup(*a, **k)
    if not getattr(Q.regularize, "_w380c", False):
        orig = Q.regularize
        def regularize(*args, **kw):
            r = orig(*args, **kw); w = r[1]
            g = torch.Generator(device=w.device); g.manual_seed(12345)
            w.mul_(1 + noise * (2 * torch.rand(w.shape, generator=g, device=w.device) - 1))
            return r
        regularize._w380c = True; Q.regularize = regularize
    return Q
engine.setup = setup
from rxq.__main__ import main
main()
