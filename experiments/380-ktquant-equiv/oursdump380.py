#!/usr/bin/env python3
"""oursdump380.py DUMPDIR -- python -m rxq quant ARGS ... with exllamav3's regularize() wrapped: writes DUMPDIR/reg.f32 (weight_r [k, n] after
regularize + global scale), su.f32, sv.f32 and g_scale.txt (17 digits) of the last tensor quantized, for comparison with ktquant's KTQ_DUMP_DIR."""
import os, sys
dump = sys.argv[1]; os.makedirs(dump, exist_ok=True)
sys.argv = ["rxq"] + sys.argv[2:]
from rxq import engine
_setup = engine.setup
def setup(*a, **k):
    Q = _setup(*a, **k)
    if not getattr(Q.regularize, "_w380", False):
        orig = Q.regularize
        def regularize(*args, **kw):
            r = orig(*args, **kw); _, w, g, su, sv = r
            w.detach().cpu().numpy().astype("float32").tofile(f"{dump}/reg.f32")
            su.detach().float().cpu().numpy().tofile(f"{dump}/su.f32"); sv.detach().float().cpu().numpy().tofile(f"{dump}/sv.f32")
            open(f"{dump}/g_scale.txt", "w").write(repr(float(g)) + "\n")
            return r
        regularize._w380 = True; Q.regularize = regularize
    return Q
engine.setup = setup
from rxq.__main__ import main
main()
