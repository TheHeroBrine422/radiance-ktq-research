#!/usr/bin/env python3
"""psp_job.py MODE SPEC.json OUT [DEVICE] -- `rxq job` with the psp encoder installed after rxq.engine.setup (MODE psp | vI | off)."""
import json, os, sys
mode, spec_p, out = sys.argv[1], sys.argv[2], sys.argv[3]; dev = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rxq import engine, job, quant
import psp_hook
if mode != "off":
    _setup = engine.setup
    def setup(device, *a, **k):
        Q = _setup(device, *a, **k)
        psp_hook.install(Q, mode, device)
        return Q
    engine.setup = setup
    _qt = quant.quantize_tensor
    def quantize_tensor(Q, ck, key, *a, **k):
        psp_hook.set_tag(key.replace("model.language_model.layers.", "L")); return _qt(Q, ck, key, *a, **k)
    quant.quantize_tensor = quantize_tensor
spec = json.load(open(spec_p))
print(json.dumps(job.run_quant(spec, out, dev)))
